// DEV COPY of wc_database_exporter.cpp — the working pipeline (database_exporter_dev).
// Change THIS file when tuning for a user; the default pipeline
// (wc_database_exporter.cpp → database_exporter) stays frozen.  Record every
// change and why in notes/<user>.md.  Outputs go to output/<timestamp>_dev.

#include "wc_database_exporter_dev.hpp"

// Set per executable by CMakeLists.txt (default = frozen pipeline, dev = working copy).
#ifndef PIPELINE_NAME
#define PIPELINE_NAME "unknown"
#endif
#ifndef PIPELINE_SRC_SHA256
#define PIPELINE_SRC_SHA256 "unknown"
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <queue>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unistd.h>
#include <rtabmap/core/Optimizer.h>
#include <rtabmap/core/RegistrationIcp.h>
#include <rtabmap/core/RegistrationInfo.h>

#include <rosbag2_cpp/reader.hpp>
#include <rosbag2_cpp/writer.hpp>
#include <rosbag2_storage/storage_filter.hpp>
#include <rosbag2_storage/storage_options.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>

#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/radius_outlier_removal.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <Eigen/Eigenvalues>

// DEV: camera yaw correction (env WC_CAMERA_YAW_DEG, default 0).  The depth
// cameras' scans AND their AprilTag detections appear rotated ~3° (CCW,
// about base_link) relative to the chair: against ground truth, rotating the
// tag detections by +3° cuts ATE rmse (odometry x16) 37.8 → 22.5 mm on 10-12-01,
// 47.7 → 37.6 mm on 10-08-01, 47.9 → 45.0 mm on R01_02 (+2°: 43.5); rotating the
// scans by +3° sharpens R01_02's walls 22.2 → 16.0 mm (between passes) with the
// map's own poses and makes its double E3–H3 wall one line.  Left and right
// camera are not reliably different (best pairs vary per recording; +3/+3 is
// within ~3 mm of the best everywhere).  Likely a ~3° yaw error in the
// cameras' extrinsics on the chair — fix there too.
static double camera_yaw_rad()
{
  const char *e = std::getenv("WC_CAMERA_YAW_DEG");
  return e ? std::atof(e) * M_PI / 180.0 : 0.0;
}
// Rotate a landmark link's measurement by the camera yaw correction.
static void rotate_landmark_link(rtabmap::Link &lk, double yaw)
{
  const rtabmap::Transform Rz(0, 0, 0, 0, 0, (float)yaw);
  if (lk.from() > 0) lk.setTransform(Rz * lk.transform());            // node -> tag, in the node (base) frame
  else               lk.setTransform(lk.transform() * Rz.inverse());  // tag -> node
}
// DEV: depth-scan translation correction (env WC_CAMERA_OFFSET_CM: "auto"
// (default) = self-calibrated per recording, see the scan offset step before
// Manhattan; "dx,dy" = fixed, cm in base_link; "0,0" = off).  The DB scans'
// localTransform is rotation-only, so the depth cameras are assumed to sit at
// base_link's origin.  Self-calibration (no ground truth): the sideways part is
// +2..+3 cm on KP_01, KP_02, R03_02, R03_03, the backward part −3..−4 cm on KP
// but −1 cm on R03 — a fixed KP value (−2.5,2) biased R03_03's pose scale the
// wrong way (0.995 vs ~1.007 needed; GT error 31/56 → 41/83 mm).
// Placing KP_01 / KP_02 scans with ground-truth poses, walls from different
// passes agree best with the scan shifted dx −2..−3 cm, dy +2 cm (both
// recordings), and the same shift on the SLAM maps' own scans improves them
// with no ground truth involved: wall spread (global p90) 51.3 → 32.8 mm KP_02,
// 42.5 → 33.4 mm KP_01; wall offset vs the GT reference map 23.9 → 19.9 /
// 24.5 → 19.5 mm median.  So it is the depth cameras' position, not the
// ground-truth tag's.  The tag detections are NOT shifted by default
// (WC_CAMERA_OFFSET_TAGS=1 does): shifting them made pose error worse
// (KP_02 37/60 → 50/78 mm, KP_01 30/52 → 34/61) — they already carry the
// cameras' position.  Default off with WC_POSES_CSV: calibrated GT trajectories
// already include this offset in their poses.
// Fixed offset only (true + dx, dy when WC_CAMERA_OFFSET_CM="dx,dy" is set and non-zero).
static bool camera_offset_m(double &dx, double &dy)
{
  // Default (0, +2) cm: the lateral part is +2..+3 cm on KP_01, KP_02, R03_02,
  // R03_03 (wall agreement on fixed SLAM poses; GT calibration on KP); the
  // backward part varies by site (KP −2..−4, R03 ~−1) and is left at 0.  With
  // the pose scale fixed it barely changes pose error but sharpens walls (wall
  // spread vs no offset: R03_03 20.8/37.8 → 15.5/31.3, KP_01 26.4/38.8 →
  // 21.9/32.5 mm).  Off by default with WC_POSES_CSV (calibrated GT
  // trajectories include the offset).
  dx = 0.0; dy = 0.02;
  const char *e = std::getenv("WC_CAMERA_OFFSET_CM");
  if (!e) {
    if (std::getenv("WC_POSES_CSV")) { dx = dy = 0.0; return false; }
    return true;
  }
  if (std::string(e) == "auto" || std::string(e) == "auto2d") { dx = dy = 0.0; return false; }
  if (std::sscanf(e, "%lf,%lf", &dx, &dy) != 2) { dx = dy = 0.0; return false; }
  dx /= 100.0; dy /= 100.0;
  return dx != 0.0 || dy != 0.0;
}
// Self-calibrate the offset: opt-in only (WC_CAMERA_OFFSET_CM=auto|auto2d).
// It failed as a default — see the scan offset step before Manhattan.
static bool camera_offset_auto()
{
  const char *e = std::getenv("WC_CAMERA_OFFSET_CM");
  return e && (std::string(e) == "auto" || std::string(e) == "auto2d");
}
static bool camera_offset_on_tags()
{
  const char *e = std::getenv("WC_CAMERA_OFFSET_TAGS");
  return e && std::atoi(e) != 0;
}
// Shift a landmark link's measurement by the camera offset (in the node's base frame).
static void offset_landmark_link(rtabmap::Link &lk, double dx, double dy)
{
  const rtabmap::Transform D((float)dx, (float)dy, 0.0f, 0.0f, 0.0f, 0.0f);
  if (lk.from() > 0) lk.setTransform(D * lk.transform());             // node -> tag
  else               lk.setTransform(lk.transform() * D.inverse());   // tag -> node
}

// ---------------------------------------------------------------------------
// add_metric / wall_thickness
// ---------------------------------------------------------------------------
void WCDatabaseExporterDev::add_metric(const char *fmt, ...)
{
  char buf[512];
  va_list args;
  va_start(args, fmt);
  vsnprintf(buf, sizeof(buf), fmt, args);
  va_end(args);
  metrics_.emplace_back(buf);
}

double WCDatabaseExporterDev::cross_pass_agreement(const std::map<int, rtabmap::Transform> &poses, double scale,
                                                   float cx, float cy, float scan_dx, float scan_dy) const
{
  constexpr int    kStride = 8, kQueries = 40000, kK = 24;
  constexpr float  kMaxD = 0.15f;
  constexpr double kSepS = 30.0;
  pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
  std::vector<double> tm;
  for (const auto &[nid, pts] : per_scan_base_) {
    if (nid <= 0) continue;
    auto pit = poses.find(nid);
    auto nit = nodes.find(nid);
    if (pit == poses.end() || nit == nodes.end()) continue;
    const rtabmap::Transform &P = pit->second;
    float r, p, y;
    P.getEulerAngles(r, p, y);
    const rtabmap::Transform Ps((float)(cx + scale * (P.x() - cx)), (float)(cy + scale * (P.y() - cy)), P.z(), r, p, y);
    const Eigen::Affine3f T = Ps.toEigen3f();
    const double t = nit->second.getStamp();
    for (size_t k = 0; k < pts.size(); k += kStride) {
      const auto &q = pts[k];
      if (q.z < 0.10f || q.z > 1.00f) continue;
      const Eigen::Vector3f w = T * Eigen::Vector3f(q.x + scan_dx, q.y + scan_dy, q.z);
      cloud->push_back(pcl::PointXYZ(w.x(), w.y(), w.z()));
      tm.push_back(t);
    }
  }
  if (cloud->size() < 1000) return 1e9;
  pcl::KdTreeFLANN<pcl::PointXYZ> kd;
  kd.setInputCloud(cloud);
  const size_t step = std::max<size_t>(1, cloud->size() / kQueries);
  pcl::Indices nn;
  std::vector<float> d2, best;
  for (size_t i = 0; i < cloud->size(); i += step) {
    if (kd.nearestKSearch(cloud->points[i], kK, nn, d2) <= 0) continue;
    for (size_t j = 0; j < nn.size(); ++j) {
      if (d2[j] > kMaxD * kMaxD) break;
      if (std::abs(tm[nn[j]] - tm[i]) >= kSepS) { best.push_back(std::sqrt(d2[j])); break; }
    }
  }
  if (best.size() < 100) return 1e9;
  std::nth_element(best.begin(), best.begin() + best.size() / 2, best.end());
  return 1000.0 * best[best.size() / 2];
}

// Pools wall-band points (z in [0.10, 1.00]) from all cleaned scans placed
// with `poses`, flattened to XY and point-strided to ~kTargetPts so every part
// of the run is represented.  Each pooled point keeps its node ID (≈ time)
// and height.  At ~kQueries sample points, the neighbours within kRadius are
// split by |node ID − sample's node ID|:
//   ref (≤ kRefWindow)  : decides whether the patch is a wall — spans
//                         ≥ kMinHeightSpan of height (rejects furniture,
//                         clutter), ≥ kMinLength along it, and is straight
//                         (λmin ≤ kMaxLineRatio·λmax; rejects corners).
//                         Classifying on a short time window means a wall
//                         doubled by misalignment between visits still counts.
//   local (≤ kLocalWindow), global (all) : robust spread (1.4826·MAD, mm) of
//                         their offsets along the ref wall normal.
// On 09-29-2.db odometry-only poses: ref 20.2 / local 22.5 / global 42.7 mm.
WCDatabaseExporterDev::WallThickness
WCDatabaseExporterDev::wall_thickness(const std::map<int, rtabmap::Transform> &poses) const
{
  constexpr float  kZlo = 0.10f, kZhi = 1.00f;
  constexpr size_t kTargetPts     = 1500000;
  constexpr size_t kQueries       = 20000;
  constexpr float  kRadius        = 0.20f;
  constexpr int    kRefWindow     = 30;     // nodes (~1 m of path)
  constexpr int    kLocalWindow   = 150;    // nodes (~6 m of path)
  constexpr int    kMinRefPts     = 30;
  constexpr float  kMinHeightSpan = 0.60f;  // m
  constexpr double kMinLength     = 0.08;   // m, sqrt(λmax) (≈ 28 cm of wall)
  constexpr double kMaxLineRatio  = 0.15;

  WallThickness out;
  size_t total = 0;
  for (const auto &[nid, pts] : per_scan_base_) total += pts.size();
  if (total == 0) return out;
  const size_t stride = std::max<size_t>(1, total / kTargetPts);

  pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
  std::vector<int>   pid;  // node ID per pooled point
  std::vector<float> pz;   // height per pooled point
  size_t k = 0;
  for (const auto &[nid, pts] : per_scan_base_) {
    auto pit = poses.find(nid);
    if (pit == poses.end()) { k += pts.size(); continue; }
    Eigen::Affine3f T = pit->second.toEigen3f();
    for (const auto &p : pts) {
      if (k++ % stride) continue;
      if (p.z < kZlo || p.z > kZhi) continue;
      Eigen::Vector3f w = T * Eigen::Vector3f(p.x, p.y, p.z);
      cloud->push_back(pcl::PointXYZ(w.x(), w.y(), 0.0f));
      pid.push_back(nid);
      pz.push_back(p.z);
    }
  }
  if (cloud->size() < (size_t)kMinRefPts) return out;

  auto robust_sigma_mm = [](std::vector<double> &d) {
    std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
    const double med = d[d.size() / 2];
    for (auto &v : d) v = std::abs(v - med);
    std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
    return 1.4826 * d[d.size() / 2] * 1000.0;
  };

  pcl::KdTreeFLANN<pcl::PointXYZ> kd;
  kd.setInputCloud(cloud);
  const size_t qstride = std::max<size_t>(1, cloud->size() / kQueries);
  std::vector<double> th_ref, th_local, th_global;
  pcl::Indices idx;
  std::vector<float> d2;
  std::vector<int> ref;
  std::vector<double> off_ref, off_local, off_global;
  for (size_t i = 0; i < cloud->size(); i += qstride) {
    if (kd.radiusSearch(cloud->points[i], kRadius, idx, d2) < kMinRefPts) continue;
    const int qn = pid[i];

    ref.clear();
    float zlo = 1e9f, zhi = -1e9f;
    for (auto j : idx)
      if (std::abs(pid[j] - qn) <= kRefWindow) {
        ref.push_back(j);
        zlo = std::min(zlo, pz[j]);
        zhi = std::max(zhi, pz[j]);
      }
    if ((int)ref.size() < kMinRefPts || zhi - zlo < kMinHeightSpan) continue;

    double mx = 0, my = 0;
    for (auto j : ref) { mx += cloud->points[j].x; my += cloud->points[j].y; }
    mx /= ref.size(); my /= ref.size();
    double a = 0, b = 0, c = 0;
    for (auto j : ref) {
      double dx = cloud->points[j].x - mx, dy = cloud->points[j].y - my;
      a += dx * dx; b += dx * dy; c += dy * dy;
    }
    a /= ref.size(); b /= ref.size(); c /= ref.size();
    const double h = std::sqrt(0.25 * (a - c) * (a - c) + b * b);
    const double lmax = 0.5 * (a + c) + h, lmin = std::max(0.0, 0.5 * (a + c) - h);
    if (std::sqrt(lmax) < kMinLength || lmin > kMaxLineRatio * lmax) continue;
    Eigen::Vector2d n = std::abs(b) > 1e-12 ? Eigen::Vector2d(b, lmin - a)
                      : (a < c ? Eigen::Vector2d(1, 0) : Eigen::Vector2d(0, 1));
    n.normalize();

    off_ref.clear(); off_local.clear(); off_global.clear();
    for (auto j : idx) {
      const double d = n.x() * (cloud->points[j].x - mx) + n.y() * (cloud->points[j].y - my);
      const int dt = std::abs(pid[j] - qn);
      off_global.push_back(d);
      if (dt <= kLocalWindow) off_local.push_back(d);
      if (dt <= kRefWindow)   off_ref.push_back(d);
    }
    th_ref.push_back(robust_sigma_mm(off_ref));
    th_local.push_back(robust_sigma_mm(off_local));
    th_global.push_back(robust_sigma_mm(off_global));
  }
  if (th_ref.empty()) return out;

  auto pct = [](std::vector<double> &v, double q) {
    const size_t at = (size_t)(q * (v.size() - 1));
    std::nth_element(v.begin(), v.begin() + at, v.end());
    return v[at];
  };
  out.n = (int)th_ref.size();
  out.ref_median_mm    = pct(th_ref, 0.5);    out.ref_p90_mm    = pct(th_ref, 0.9);
  out.local_median_mm  = pct(th_local, 0.5);  out.local_p90_mm  = pct(th_local, 0.9);
  out.global_median_mm = pct(th_global, 0.5); out.global_p90_mm = pct(th_global, 0.9);
  return out;
}

void WCDatabaseExporterDev::report_wall_thickness(const std::string &label,
                                               const std::map<int, rtabmap::Transform> &poses)
{
  const WallThickness wt = wall_thickness(poses);

  // analysis/: per-stage pose dump for offline evaluation (no effect on the pipeline)
  {
    std::string tag = label;
    tag.erase(tag.find_last_not_of(' ') + 1);
    std::replace(tag.begin(), tag.end(), ' ', '_');
    std::ofstream pf(output_path_ + "/poses_" + tag + ".csv");
    pf << "id,stamp,x,y,z,qx,qy,qz,qw\n";
    for (const auto &[nid, T] : poses) {
      if (nid <= 0) continue;
      auto nit = nodes.find(nid);
      const Eigen::Quaternionf q = T.getQuaternionf();
      pf << nid << ',' << std::setprecision(17) << (nit != nodes.end() ? nit->second.getStamp() : 0.0)
         << std::setprecision(9) << ',' << T.x() << ',' << T.y() << ',' << T.z() << ','
         << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << '\n';
    }
  }

  const std::string line = "walls " + label + ": ref(±30) %.1f / local(±150) %.1f / global %.1f mm median"
                           "   p90 %.1f / %.1f / %.1f   (n=%d)";
  printf(("[walls] " + line + "\n").c_str(),
         wt.ref_median_mm, wt.local_median_mm, wt.global_median_mm,
         wt.ref_p90_mm, wt.local_p90_mm, wt.global_p90_mm, wt.n);
  add_metric(line.c_str(),
             wt.ref_median_mm, wt.local_median_mm, wt.global_median_mm,
             wt.ref_p90_mm, wt.local_p90_mm, wt.global_p90_mm, wt.n);
}

// ---------------------------------------------------------------------------
// load_bag_detections
// ---------------------------------------------------------------------------
// Reads AprilTag poses from the bag file alongside the database.
// Convention: db at "foo/jb-KEEP.db" → bag at "foo/jb-KEEP-detections/".
// The run's full recording (route_study_data "foo/KP_01_mapping/") is NOT used
// here: those DBs carry no camera calibration, so its camera → tag transforms
// would be applied with an identity camera pose (KP_01: ground-truth error
// 340 mm median with them vs 29 mm from the DB's own tag links).  That bag is
// read for ground truth only (see "Ground truth" below).
//
// Reads /tf messages. The apriltag_ros node publishes
// "camera_frame → tag_X" transforms on /tf whenever a tag is detected.
// If the bag is a full recording, the ground-truth tracker's ceiling camera
// "ceiling_camera → tagStandard41h12:N" transforms on the same /tf (the tag on
// the wheelchair) are not landmark sightings and are skipped.
// We collect those, apply the camera's localTransform to get body→tag,
// then match each detection to the nearest DB node by timestamp.
//
// All observations are merged into raw_landmark_links so the tag stats and
// re-optimisation code sees the denser data.
// ---------------------------------------------------------------------------
std::multimap<int, std::pair<int, rtabmap::Transform>>
WCDatabaseExporterDev::load_bag_detections(const rtabmap::ParametersMap & /*parameters*/)
{
  std::multimap<int, std::pair<int, rtabmap::Transform>> result;

  // ── 1. Derive bag path from database path ──────────────────────────────
  std::string bag_path = rtabmap_database_path_;
  auto dot = bag_path.rfind(".db");
  if (dot == std::string::npos) {
    printf("[bag] Cannot derive detections bag path — DB path '%s' has no .db extension\n",
           bag_path.c_str());
    return result;
  }
  bag_path = bag_path.substr(0, dot) + "-detections";
  std::string meta_path = bag_path + "/metadata.yaml";
  if (access(meta_path.c_str(), F_OK) != 0) {
    printf("[bag] No detections bag found at '%s' — skipping bag augmentation\n",
           bag_path.c_str());
    return result;
  }
  printf("\n[bag] ── Loading detections bag ────────────────────────────────\n");
  printf("[bag] Path : %s\n", bag_path.c_str());

  // ── 2. Build timestamp → node_id lookup from loaded DB nodes ──────────
  std::map<double, int> stamp_to_node;
  for (const auto &[nid, sig] : nodes) {
    double s = sig.getStamp();
    if (s > 1e6)
      stamp_to_node[s] = nid;
  }
  printf("[bag] DB nodes with valid timestamps: %zu  (of %zu total)\n",
         stamp_to_node.size(), nodes.size());
  if (stamp_to_node.empty()) {
    printf("[bag] No usable node timestamps — cannot match bag messages\n");
    return result;
  }
  double t0 = stamp_to_node.begin()->first;
  double t1 = stamp_to_node.rbegin()->first;
  printf("[bag] DB timestamp range: %.3f → %.3f  (duration %.1f s)\n",
         t0, t1, t1 - t0);

  // ── 3. Build camera calibration table ─────────────────────────────────
  struct CamCal {
    rtabmap::Transform local_tf;
    std::string name;
  };
  std::vector<CamCal> cam_cals;
  for (const auto &[nid, sig] : nodes) {
    const auto &models = sig.sensorData().cameraModels();
    if (models.empty()) continue;
    printf("[bag] Camera models from node %d (%zu cameras):\n", nid, models.size());
    for (int ci = 0; ci < (int)models.size(); ++ci) {
      const auto &m = models[ci];
      CamCal cc;
      cc.name     = m.name().empty() ? ("cam" + std::to_string(ci)) : m.name();
      cc.local_tf = m.localTransform();
      cam_cals.push_back(cc);
      printf("[bag]   [%d] name='%s'  localTransform: tx=%.3f ty=%.3f tz=%.3f\n",
             ci, cc.name.c_str(), cc.local_tf.x(), cc.local_tf.y(), cc.local_tf.z());
    }
    break;
  }
  if (cam_cals.empty()) {
    printf("[bag] WARNING: No camera calibration in DB — using identity localTransform\n");
    CamCal cc;
    cc.name     = "identity";
    cc.local_tf = rtabmap::Transform::getIdentity();
    cam_cals.push_back(cc);
  }

  // ── 4. Helper lambdas ──────────────────────────────────────────────────
  auto is_tag_frame = [](const std::string &frame) -> bool {
    if (frame.find("tag") == std::string::npos &&
        frame.find("Tag") == std::string::npos) return false;
    for (char c : frame) if (std::isdigit(c)) return true;
    return false;
  };

  auto extract_last_int = [](const std::string &s) -> int {
    int end = -1;
    for (int i = (int)s.size() - 1; i >= 0; --i) {
      if (std::isdigit(s[i])) { end = i; break; }
    }
    if (end < 0) return -1;
    int start = end;
    while (start > 0 && std::isdigit(s[start - 1])) --start;
    return std::stoi(s.substr(start, end - start + 1));
  };

  auto pick_camera = [&](const std::string &parent_frame) -> const CamCal & {
    for (const auto &cc : cam_cals)
      if (parent_frame.find(cc.name) != std::string::npos ||
          cc.name.find(parent_frame) != std::string::npos)
        return cc;
    bool has_left  = parent_frame.find("left")  != std::string::npos;
    bool has_right = parent_frame.find("right") != std::string::npos;
    if ((has_left || has_right) && cam_cals.size() >= 2) {
      int idx_neg = 0, idx_pos = 0;
      for (int i = 1; i < (int)cam_cals.size(); ++i) {
        if (cam_cals[i].local_tf.x() < cam_cals[idx_neg].local_tf.x()) idx_neg = i;
        if (cam_cals[i].local_tf.x() > cam_cals[idx_pos].local_tf.x()) idx_pos = i;
      }
      return cam_cals[has_left ? idx_neg : idx_pos];
    }
    return cam_cals[0];
  };

  // ── 5. Open bag ────────────────────────────────────────────────────────
  rosbag2_cpp::Reader reader;
  rosbag2_storage::StorageOptions storage_opts;
  storage_opts.uri        = bag_path;
  storage_opts.storage_id = "mcap";
  try {
    reader.open(storage_opts);
  } catch (const std::exception &e) {
    printf("[bag] Failed to open bag: %s\n", e.what());
    return result;
  }
  // The run's bag also holds scans, images, etc.; only /tf is needed.
  rosbag2_storage::StorageFilter tf_only;
  tf_only.topics = {"/tf"};
  reader.set_filter(tf_only);

  // ── 6. Read /tf messages ───────────────────────────────────────────────
  constexpr double kMaxDt   = 0.5;
  constexpr double kMinDist = 0.05;
  constexpr double kMaxDist = 8.0;

  rclcpp::Serialization<tf2_msgs::msg::TFMessage> tf_serializer;
  int n_tf_msgs = 0, n_tag_tf = 0, n_no_match = 0, n_ground_truth_cam = 0;
  int n_large_dt = 0, n_bad_pose = 0, n_out_of_range = 0, n_ok = 0;
  double max_dt_seen = 0.0;
  std::map<int, int> tag_counts;
  std::set<std::string> seen_tag_frames, seen_parent_frames;

  while (reader.has_next()) {
    auto storage_msg = reader.read_next();
    if (storage_msg->topic_name != "/tf") continue;
    ++n_tf_msgs;

    rclcpp::SerializedMessage sm(*storage_msg->serialized_data);
    tf2_msgs::msg::TFMessage tf_msg;
    tf_serializer.deserialize_message(&sm, &tf_msg);

    for (const auto &ts : tf_msg.transforms) {
      if (!is_tag_frame(ts.child_frame_id)) continue;
      if (ts.header.frame_id.find("ceiling") != std::string::npos) { ++n_ground_truth_cam; continue; }
      ++n_tag_tf;
      seen_tag_frames.insert(ts.child_frame_id);
      seen_parent_frames.insert(ts.header.frame_id);

      int tag_id = extract_last_int(ts.child_frame_id);
      if (tag_id < 0) { ++n_bad_pose; continue; }

      double stamp = ts.header.stamp.sec + ts.header.stamp.nanosec * 1e-9;

      auto it_hi = stamp_to_node.lower_bound(stamp);
      int    best_node = -1;
      double best_dt   = 1e9;
      if (it_hi != stamp_to_node.end()) {
        double dt = std::abs(it_hi->first - stamp);
        if (dt < best_dt) { best_dt = dt; best_node = it_hi->second; }
      }
      if (it_hi != stamp_to_node.begin()) {
        --it_hi;
        double dt = std::abs(it_hi->first - stamp);
        if (dt < best_dt) { best_dt = dt; best_node = it_hi->second; }
      }
      if (best_node < 0)    { ++n_no_match;  continue; }
      if (best_dt > kMaxDt) { ++n_large_dt;  continue; }
      max_dt_seen = std::max(max_dt_seen, best_dt);

      const auto &tr = ts.transform;
      double tx = tr.translation.x, ty = tr.translation.y, tz = tr.translation.z;
      double dist = std::sqrt(tx*tx + ty*ty + tz*tz);
      if (dist < kMinDist || dist > kMaxDist) { ++n_out_of_range; continue; }

      rtabmap::Transform cam_to_tag(
          (float)tx, (float)ty, (float)tz,
          (float)tr.rotation.x, (float)tr.rotation.y,
          (float)tr.rotation.z, (float)tr.rotation.w);
      if (cam_to_tag.isNull()) { ++n_bad_pose; continue; }

      const CamCal &cc = pick_camera(ts.header.frame_id);
      rtabmap::Transform body_to_tag = cc.local_tf * cam_to_tag;
      if (body_to_tag.isNull()) { ++n_bad_pose; continue; }

      ++n_ok;
      tag_counts[tag_id]++;
      result.insert({best_node, {tag_id, body_to_tag}});
    }
  }

  // ── 7. Summary ─────────────────────────────────────────────────────────
  printf("[bag] /tf messages read            : %d\n", n_tf_msgs);
  printf("[bag] Ceiling (ground truth) skipped: %d\n", n_ground_truth_cam);
  printf("[bag] Tag transforms found         : %d\n", n_tag_tf);
  printf("[bag] Tag frame IDs seen           :");
  for (const auto &f : seen_tag_frames) printf(" %s", f.c_str());
  printf("\n");
  printf("[bag] Camera frames seen → model mapping:\n");
  for (const auto &f : seen_parent_frames) {
    const CamCal &chosen = pick_camera(f);
    printf("[bag]   %-45s → '%s' (tx=%.3f)\n",
           f.c_str(), chosen.name.c_str(), chosen.local_tf.x());
  }
  printf("[bag] No DB node match             : %d\n", n_no_match);
  printf("[bag] Timestamp gap > %.1f s       : %d\n", kMaxDt, n_large_dt);
  printf("[bag] Max gap seen                 : %.1f ms\n", max_dt_seen * 1000.0);
  printf("[bag] Bad pose                     : %d\n", n_bad_pose);
  printf("[bag] Out of range                 : %d\n", n_out_of_range);
  printf("[bag] Accepted observations        : %d\n", n_ok);
  printf("[bag] Per-tag counts from bag:\n");
  for (const auto &[tid, cnt] : tag_counts)
    printf("[bag]   Tag %2d : %d observations\n", tid, cnt);
  printf("[bag] ─────────────────────────────────────────────────────────\n\n");

  return result;
}

// ---------------------------------------------------------------------------

WCDatabaseExporterDev::~WCDatabaseExporterDev() {}

// ---------------------------------------------------------------------------
// initialize_rtabmap_database
// ---------------------------------------------------------------------------
// Load DB, augment landmark links with bag detections, run 3-pass GTSAM
// re-optimization, then store tag_obs_ and viz_poses_ for the grid overlay.
// ---------------------------------------------------------------------------
bool WCDatabaseExporterDev::initialize_rtabmap_database()
{
  // Never write into the input DB.  Rtabmap::init() writes its search index
  // into the DB it opens, and closing with save (the destructor default)
  // rewrites Admin.opt_poses -- the live session's graph.  Work on a /tmp copy
  // that is deleted when this function returns; rtabmap_database_path_ stays
  // the original (bag lookup and metrics use its name).
  const std::string work_db = "/tmp/database_exporter_" + std::to_string(::getpid()) + ".db";
  std::filesystem::copy_file(rtabmap_database_path_, work_db,
                             std::filesystem::copy_options::overwrite_existing);
  struct RemoveOnExit {
    std::string p;
    ~RemoveOnExit() { std::error_code ec; std::filesystem::remove(p, ec); }
  } remove_work_db{work_db};
  printf("Working on a copy of the database: %s\n", work_db.c_str());

  rtabmap::ParametersMap parameters;
  rtabmap::DBDriver *driver = rtabmap::DBDriver::create();

  std::multimap<int, rtabmap::Link> raw_landmark_links;
  if (driver->openConnection(work_db)) {
    parameters = driver->getLastParameters();
    std::multimap<int, rtabmap::Link> all_raw_links;
    driver->getAllLinks(all_raw_links, true, true);
    for (const auto &kv : all_raw_links)
      if (kv.second.type() == rtabmap::Link::kLandmark)
        raw_landmark_links.insert(kv);
    driver->closeConnection(false);
  } else {
    std::cerr << "Failed to open database: " << rtabmap_database_path_ << "\n";
    return false;
  }
  delete driver;

  // Print Marker parameters so we can verify tag size matches physical tags.
  printf("\n--- Marker parameters from DB ---\n");
  for (const auto &[key, val] : parameters)
    if (key.find("Marker/") != std::string::npos)
      printf("  %s = %s\n", key.c_str(), val.c_str());
  printf("---------------------------------\n\n");

  // Load DB and get optimized pose graph.
  UTimer timer;
  printf("Loading database: %s\n", rtabmap_database_path_.c_str());
  rtabmap::Rtabmap rtabmap;
  rtabmap.init(parameters, work_db);
  printf("Loaded in %.2f s\n", timer.ticks());

  printf("Optimizing map...\n");
  rtabmap.getGraph(optimizedPoses, links, true, true, &nodes, true, true, true, true);
  printf("Optimized: %zu poses (%.2f s)\n", optimizedPoses.size(), timer.ticks());
  rtabmap.close(false);  // everything needed is in memory now; don't save into the copy either

  if (optimizedPoses.empty()) {
    std::cerr << "No optimized poses found\n";
    return false;
  }

  // ── Odometry turn-scale correction (env WC_ODOM_YAW_SCALE, default 1 = off) ─
  // Wheel odometry over-rotates by 4.1% on every GT recording (odom/GT turn
  // ratio 1.041 on 10-07-01, 10-07-03, 10-08-01; distance scale 1.00), i.e. the
  // configured track width is ~4% small.  Scaling each odometry link's yaw by
  // 1/1.041 = 0.9606 undoes it offline; the translation is rotated by the
  // half-step yaw change so the step keeps its mid-step heading.  The graph
  // re-solve below then starts from these corrected links.
  double odom_yaw_scale = 1.0;
  if (const char *e = std::getenv("WC_ODOM_YAW_SCALE")) odom_yaw_scale = std::atof(e);
  if (odom_yaw_scale != 1.0) {
    int n_scaled = 0;
    for (auto &kv : links) {
      rtabmap::Link &lk = kv.second;
      if (lk.type() != rtabmap::Link::kNeighbor && lk.type() != rtabmap::Link::kNeighborMerged) continue;
      float x, y, z, roll, pitch, yaw;
      lk.transform().getTranslationAndEulerAngles(x, y, z, roll, pitch, yaw);
      const float dyaw = (float)((odom_yaw_scale - 1.0) * yaw);
      const float c = std::cos(0.5f * dyaw), s = std::sin(0.5f * dyaw);
      lk.setTransform(rtabmap::Transform(c * x - s * y, s * x + c * y, z, roll, pitch, yaw + dyaw));
      ++n_scaled;
    }
    printf("[odom] scaled yaw of %d odometry links by %.4f\n", n_scaled, odom_yaw_scale);
    add_metric("odom yaw scale: %.4f applied to %d neighbour links (WC_ODOM_YAW_SCALE)", odom_yaw_scale, n_scaled);
  } else {
    add_metric("odom yaw scale: 1.0 (off)");
  }
  // ── Odometry distance-scale correction (env WC_ODOM_SCALE, default 1 = off) ─
  // KP_01 / KP_02: odometry covers 0.974 / 0.977 of the ground-truth path over
  // 5 s windows, and the final map comes out 0.6–1.1 % small (the tag links
  // don't pull the scale back).  Scaling each odometry link's translation fixes
  // it before the graph re-solve; see also WC_POSE_SCALE.
  {
    double odom_scale = 1.0;
    if (const char *e = std::getenv("WC_ODOM_SCALE")) odom_scale = std::atof(e);
    if (odom_scale > 0.9 && odom_scale < 1.1 && odom_scale != 1.0) {
      int n_scaled = 0;
      for (auto &kv : links) {
        rtabmap::Link &lk = kv.second;
        if (lk.type() != rtabmap::Link::kNeighbor && lk.type() != rtabmap::Link::kNeighborMerged) continue;
        float x, y, z, roll, pitch, yaw;
        lk.transform().getTranslationAndEulerAngles(x, y, z, roll, pitch, yaw);
        lk.setTransform(rtabmap::Transform((float)(odom_scale * x), (float)(odom_scale * y), z, roll, pitch, yaw));
        ++n_scaled;
      }
      printf("[odom] scaled distance of %d odometry links by %.4f\n", n_scaled, odom_scale);
      add_metric("odom distance scale: %.4f applied to %d neighbour links (WC_ODOM_SCALE)", odom_scale, n_scaled);
    } else {
      add_metric("odom distance scale: 1.0 (off)");
    }
  }

  // ── Odometry heading from the wheel_odom twist (env WC_ODOM_TWIST_YAW=1 enables; default off) ──
  // KP_04 (2026-11-13): LUCI's clock jumped mid-run and the wheel_odom node
  // discarded encoder frames ("Encoder dt 379 ms exceeds 150 ms guard,
  // discarding frame"), so its *pose* skipped ~15 deg of an in-place spin while
  // its published *twist* kept the right turn rate (integral of wz matched GT
  // to 0.7 deg over that spin).  The DB odometry (/odometry/filtered) follows
  // the wheel_odom pose.  Each neighbour link gets the rotation the pose lost
  // over the link's time span:
  //   c(t) = integral(wz dt) - pose yaw change of /wheel_odom since its start
  //   link yaw += c(t_to) - c(t_from)   (translation turned by half of it)
  // Pose-graph replica vs GT, tag scale 1.025 (six recordings): KP_02 33/77 ->
  // 27/54 mm, BK_01 26/58 -> 25/53, R03_03 24/42 -> 23/40, KP_01 and KP_04
  // unchanged, R03_02 24/41 -> 26/43; KP_04 heading error around the spin max
  // 7.9 -> 1.7 deg.  Applying it only to links above a threshold was worse.
  // Bag: WC_GT_BAG, else <db dir>/<db name>_mapping (the run's own bag).
  {
    const char *e_tw = std::getenv("WC_ODOM_TWIST_YAW");
    const bool tw_on = e_tw && std::atoi(e_tw) != 0;
    std::string tw_bag;
    if (const char *b = std::getenv("WC_GT_BAG")) tw_bag = b;
    else {
      const std::string db = rtabmap_database_path_;
      const size_t sl = db.rfind('/');
      const std::string dir = sl == std::string::npos ? "." : db.substr(0, sl);
      std::string name = sl == std::string::npos ? db : db.substr(sl + 1);
      if (name.size() > 3 && name.compare(name.size() - 3, 3, ".db") == 0) name.resize(name.size() - 3);
      tw_bag = dir + "/" + name + "_mapping";
    }
    if (!tw_on) {
      add_metric("odom twist yaw: off (WC_ODOM_TWIST_YAW=1 enables)");
    } else if (access((tw_bag + "/metadata.yaml").c_str(), F_OK) != 0) {
      add_metric("odom twist yaw: no bag at %s (set WC_GT_BAG) — off", tw_bag.c_str());
    } else {
      struct WS { double t, yaw, wz; };
      std::vector<WS> ws;
      try {
        rosbag2_cpp::Reader rd;
        rosbag2_storage::StorageOptions so;
        so.uri = tw_bag;
        so.storage_id = "mcap";
        rd.open(so);
        rosbag2_storage::StorageFilter filt;
        filt.topics = {"/wheel_odom"};
        rd.set_filter(filt);
        rclcpp::Serialization<nav_msgs::msg::Odometry> ser;
        while (rd.has_next()) {
          auto m = rd.read_next();
          rclcpp::SerializedMessage sm(*m->serialized_data);
          nav_msgs::msg::Odometry msg;
          ser.deserialize_message(&sm, &msg);
          const auto &q = msg.pose.pose.orientation;
          ws.push_back({msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec,
                        std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)),
                        msg.twist.twist.angular.z});
        }
      } catch (const std::exception &ex) {
        printf("[odom] could not read /wheel_odom from %s: %s\n", tw_bag.c_str(), ex.what());
        ws.clear();
      }
      if (ws.size() < 100) {
        add_metric("odom twist yaw: only %zu /wheel_odom messages in %s — off", ws.size(), tw_bag.c_str());
      } else {
        std::sort(ws.begin(), ws.end(), [](const WS &a, const WS &b) { return a.t < b.t; });
        // cc[k] = integral of wz (trapezoid) - unwrapped pose yaw change, both since ws[0]
        std::vector<double> tt(ws.size()), cc(ws.size());
        double integ = 0.0, yaw_unw = 0.0;
        tt[0] = ws[0].t; cc[0] = 0.0;
        for (size_t k = 1; k < ws.size(); ++k) {
          integ += 0.5 * (ws[k].wz + ws[k - 1].wz) * (ws[k].t - ws[k - 1].t);
          yaw_unw += std::atan2(std::sin(ws[k].yaw - ws[k - 1].yaw), std::cos(ws[k].yaw - ws[k - 1].yaw));
          tt[k] = ws[k].t; cc[k] = integ - yaw_unw;
        }
        auto c_at = [&](double t) {
          if (t <= tt.front()) return cc.front();
          if (t >= tt.back()) return cc.back();
          const size_t k = std::upper_bound(tt.begin(), tt.end(), t) - tt.begin();
          const double u = (t - tt[k - 1]) / std::max(1e-9, tt[k] - tt[k - 1]);
          return cc[k - 1] + u * (cc[k] - cc[k - 1]);
        };
        int n_fixed = 0, n_big = 0, n_nostamp = 0;
        double max_m = 0.0;
        std::vector<double> absm;
        for (auto &kv : links) {
          rtabmap::Link &lk = kv.second;
          if (lk.type() != rtabmap::Link::kNeighbor && lk.type() != rtabmap::Link::kNeighborMerged) continue;
          auto nf = nodes.find(lk.from()), nt = nodes.find(lk.to());
          if (nf == nodes.end() || nt == nodes.end()) { ++n_nostamp; continue; }
          const double m = c_at(nt->second.getStamp()) - c_at(nf->second.getStamp());
          float x, y, z, roll, pitch, yaw;
          lk.transform().getTranslationAndEulerAngles(x, y, z, roll, pitch, yaw);
          const float c = std::cos(0.5f * (float)m), s = std::sin(0.5f * (float)m);
          lk.setTransform(rtabmap::Transform(c * x - s * y, s * x + c * y, z, roll, pitch, yaw + (float)m));
          ++n_fixed;
          absm.push_back(std::fabs(m));
          if (std::fabs(m) > M_PI / 180.0) ++n_big;
          max_m = std::max(max_m, std::fabs(m));
        }
        double med = 0.0;
        if (!absm.empty()) {
          std::nth_element(absm.begin(), absm.begin() + absm.size() / 2, absm.end());
          med = absm[absm.size() / 2];
        }
        printf("[odom] twist yaw: %d neighbour links corrected from %zu /wheel_odom messages; pose lost %+.1f deg over the run\n",
               n_fixed, ws.size(), cc.back() * 180.0 / M_PI);
        add_metric("odom twist yaw (WC_ODOM_TWIST_YAW=1): %d neighbour links from the /wheel_odom twist (%d without stamps); "
                   "wheel_odom pose vs integral(wz) over the run %+.1f deg; per link |change| median %.3f deg, max %.1f deg, %d links > 1 deg",
                   n_fixed, n_nostamp, cc.back() * 180.0 / M_PI, med * 180.0 / M_PI, max_m * 180.0 / M_PI, n_big);
      }
    }
  }

  // ── Tag distance scale (env WC_TAG_SCALE, default 1.025) ────────────────
  // The tag detections read ~2.5 % short (tag size in the detector config or
  // the detecting camera's focal length slightly off).  Evidence (pose-graph
  // replica, odometry + position-only tags, vs ground truth, 2026-11-12): the
  // harder the graph follows the tags, the smaller the map (scale GT wants
  // 1.014 → 1.020 on KP_02 as tag σ goes 45 → 4.5 cm), and with the tag
  // translations x1.025 the scale GT wants is ~1.000 on all four recordings
  // and the error drops (σ 22 cm): KP_01 27/50 → 15/29, R03_02 42/67 → 24/41,
  // R03_03 33/62 → 24/42, KP_02 51/115 → 33/77 mm (before Manhattan).  This
  // replaces the fixed after-the-fact pose scale 1.008, which compensated for
  // the same thing.  Applied to every landmark link's translation (scaling a
  // transform's translation also scales its inverse's, so both directions).
  // Check on the chair: printed tag size vs the detector's configured size.
  {
    double tag_scale = 1.025;
    if (const char *e = std::getenv("WC_TAG_SCALE")) tag_scale = std::atof(e);
    if (tag_scale > 0.9 && tag_scale < 1.1 && tag_scale != 1.0) {
      auto scale_link = [&](rtabmap::Link &lk) {
        float x, y, z, r, p, yw;
        lk.transform().getTranslationAndEulerAngles(x, y, z, r, p, yw);
        lk.setTransform(rtabmap::Transform((float)(tag_scale * x), (float)(tag_scale * y), (float)(tag_scale * z), r, p, yw));
      };
      int n = 0, n_raw = 0;
      for (auto &kv : links)
        if (kv.second.type() == rtabmap::Link::kLandmark) { scale_link(kv.second); ++n; }
      for (auto &kv : raw_landmark_links) { scale_link(kv.second); ++n_raw; }
      printf("[tags] distance scale %.4f on %d graph / %d raw landmark links\n", tag_scale, n, n_raw);
      add_metric("tag distance scale (WC_TAG_SCALE): %.4f on %d graph / %d raw landmark links", tag_scale, n, n_raw);
    } else {
      add_metric("tag distance scale (WC_TAG_SCALE): 1.0 (off)");
    }
  }

  // ── DEV: camera yaw correction on tag detections (env WC_CAMERA_YAW_DEG) ─
  if (const double cy = camera_yaw_rad(); cy != 0.0) {
    int n = 0, n_raw = 0;
    for (auto &kv : links)
      if (kv.second.type() == rtabmap::Link::kLandmark) { rotate_landmark_link(kv.second, cy); ++n; }
    for (auto &kv : raw_landmark_links) { rotate_landmark_link(kv.second, cy); ++n_raw; }
    printf("[camera] yaw correction %.2f deg on %d graph / %d raw landmark links\n", cy * 180.0 / M_PI, n, n_raw);
    add_metric("camera yaw correction (WC_CAMERA_YAW_DEG): %.2f deg on scans and tag detections (%d graph / %d raw landmark links)",
               cy * 180.0 / M_PI, n, n_raw);
  }
  // ── DEV: camera translation correction (env WC_CAMERA_OFFSET_CM) ─────────
  {
    double odx, ody;
    if (camera_offset_m(odx, ody)) {
      int n = 0, n_raw = 0;
      if (camera_offset_on_tags()) {
        for (auto &kv : links)
          if (kv.second.type() == rtabmap::Link::kLandmark) { offset_landmark_link(kv.second, odx, ody); ++n; }
        for (auto &kv : raw_landmark_links) { offset_landmark_link(kv.second, odx, ody); ++n_raw; }
      }
      printf("[camera] offset correction (%.1f, %.1f) cm on scans and %d graph / %d raw landmark links\n", odx * 100, ody * 100, n, n_raw);
      add_metric("camera offset correction (WC_CAMERA_OFFSET_CM): (%.1f, %.1f) cm on scans%s (%d graph / %d raw landmark links)",
                 odx * 100, ody * 100, camera_offset_on_tags() ? " and tag detections (WC_CAMERA_OFFSET_TAGS=1)" : " only", n, n_raw);
    } else {
      add_metric("camera offset correction (fixed): %s", camera_offset_auto()
                 ? "none — self-calibrated before Manhattan (WC_CAMERA_OFFSET_CM=auto)"
                 : "off (WC_CAMERA_OFFSET_CM=0,0, or a WC_POSES_CSV trajectory that includes it)");
    }
  }

  // ── DEV: drop tags (env WC_TAG_EXCLUDE="44" or "44,9") ──────────────────
  // R01_02: tag 44 is seen 162 times from ~2.25 m during t = 210–284 s; its
  // detections scatter 52 mm (GT poses), the worst of 40 tags on every GT
  // recording, and with that many of them the graph bends the trajectory to
  // fit them: graph error 70 mm vs odometry 21 mm in 180–300 s, and the
  // E3–H3 wall splits into extra lines.  Without tag 44 (Python replica of
  // this graph): ATE rmse 53.3 → 42.8 mm on R01_02; 10-12-01 / 10-08-01 within 1 mm.
  // Every link touching the tag and its landmark pose are removed.
  {
    std::set<int> excl;
    if (const char *e = std::getenv("WC_TAG_EXCLUDE")) {
      std::string s = e;
      for (char &ch : s) if (ch == ',' || ch == ';') ch = ' ';
      std::istringstream ss(s);
      int id;
      while (ss >> id) excl.insert(std::abs(id));
    }
    if (!excl.empty()) {
      auto touches = [&](const rtabmap::Link &lk) {
        return (lk.to() < 0 && excl.count(-lk.to())) || (lk.from() < 0 && excl.count(-lk.from()));
      };
      int n_links = 0, n_raw = 0;
      for (auto it = links.begin(); it != links.end();)
        if (touches(it->second)) { it = links.erase(it); ++n_links; } else ++it;
      for (auto it = raw_landmark_links.begin(); it != raw_landmark_links.end();)
        if (touches(it->second)) { it = raw_landmark_links.erase(it); ++n_raw; } else ++it;
      std::string list;
      for (int id : excl) { optimizedPoses.erase(-id); list += (list.empty() ? "" : ",") + std::to_string(id); }
      printf("[tags] excluded tag(s) %s: removed %d graph links, %d raw landmark links\n", list.c_str(), n_links, n_raw);
      add_metric("tags excluded (WC_TAG_EXCLUDE): %s — %d graph links, %d raw landmark links removed",
                 list.c_str(), n_links, n_raw);
    }
  }

  // ── DEV: odometry link weight (env WC_ODOM_INFO_SCALE, default 1) ───────
  // The DB gives every odometry link σ ≈ 3.2 cm / 1.8° per step, far looser
  // than the wheels are since the wheel-base fix, so tag noise moves the
  // trajectory easily.  Multiplying the odometry information by 16 (σ / 4):
  // 10-12-01 ATE rmse 44.8 → 37.8 mm, p90 74 → 56 mm; with tag 44 excluded
  // R01_02 42.8 → 44.1 mm but the E3–H3 wall becomes one line.  (An older
  // test on 09-29-2.db judged tighter odometry worse, but by the wall metric,
  // before ground truth and before the wheel-base fix.)
  {
    double s = 1.0;
    if (const char *e = std::getenv("WC_ODOM_INFO_SCALE")) s = std::atof(e);
    if (s > 0.0 && s != 1.0) {
      int n = 0;
      for (auto &kv : links) {
        rtabmap::Link &lk = kv.second;
        if (lk.type() != rtabmap::Link::kNeighbor && lk.type() != rtabmap::Link::kNeighborMerged) continue;
        lk.setInfMatrix(lk.infMatrix() * s);
        ++n;
      }
      printf("[odom] scaled the information of %d odometry links by %.2f\n", n, s);
      add_metric("odometry link weight: information x%.2f on %d neighbour links (WC_ODOM_INFO_SCALE)", s, n);
    }
  }

  // ── Tag-link weights, used by this graph stage AND the tag GTSAM passes ─
  // The live DB weights over-constrain the tags, and tag orientation is much
  // noisier than tag position, so: σ ≈ 45 cm per observation, orientation
  // effectively ignored (position-only landmarks).
  // Previous tag-GTSAM values: lin 0.02 / ang 0.05; before that 0.005.
  // Tag position variance: env WC_TAG_VAR (default 0.05, σ ≈ 22 cm; was 0.2).
  // With the tag distance scale fixed (WC_TAG_SCALE), firmer tags help:
  // replica GT error at scale 1.025, var 0.2 / 0.05: KP_02 36/88 → 33/77,
  // KP_01 17/31 → 15/29, R03_02 25/42 → 24/41, R03_03 23/41 → 24/42 mm.  Firmer
  // still (0.005) is worse everywhere; a robust (Huber) loss was far worse.
  double landmark_var_linear = 0.05;
  if (const char *e = std::getenv("WC_TAG_VAR")) landmark_var_linear = std::atof(e);
  constexpr double landmark_var_angular = 999.0;

  // Re-solve RTAB-Map's graph with every stored landmark link reweighted,
  // starting from RTAB-Map's own solution (odometry links keep DB weights).
  {
    cv::Mat lm_inf = cv::Mat::zeros(6, 6, CV_64FC1);
    lm_inf.at<double>(0,0) = lm_inf.at<double>(1,1) = lm_inf.at<double>(2,2) = 1.0 / landmark_var_linear;
    lm_inf.at<double>(3,3) = lm_inf.at<double>(4,4) = lm_inf.at<double>(5,5) = 1.0 / landmark_var_angular;
    int n_lm = 0;
    for (auto &kv : links)
      if (kv.second.type() == rtabmap::Link::kLandmark) { kv.second.setInfMatrix(lm_inf); ++n_lm; }
    rtabmap::Optimizer *opt = rtabmap::Optimizer::create(parameters);
    cv::Mat cov;
    std::map<int, rtabmap::Transform> g =
        opt->optimize(optimizedPoses.lower_bound(1)->first, optimizedPoses, links, cov);
    delete opt;
    if (!g.empty()) optimizedPoses = g;
    else std::cerr << "[graph] landmark-reweighted re-optimization failed, keeping RTAB-Map's poses\n";
    add_metric("graph stage: %d landmark links reweighted lin=%.3f ang=%.1f, re-opt %s",
               n_lm, landmark_var_linear, landmark_var_angular, g.empty() ? "FAILED" : "ok");
  }
  rtabmap_graph_poses_ = optimizedPoses;

  // ── Tighten odometry (neighbour) links ────────────────────────────────
  // The DB stores a constant default on every neighbour link (σ ≈ 3.2 cm,
  // 1.8° per ~4 cm step on 09-29-2.db), far looser than real odometry over a
  // few cm.  That lets tag-detection noise jitter each node independently and
  // stops nodes between ICP query nodes from following their corrections.
  // Replace the x, y, yaw information with σ = base + fraction of the step.
  //
  // DISABLED: on 09-29-2.db this made everything worse (tag spread 14.9 →
  // 26.7 mm, tag-GTSAM global walls 26.9 → 34.6 mm, final ICP 24 → 29 mm).
  // The odometry genuinely drifts at the few-cm scale, and the loose DB
  // default is what lets the tags correct it.
  constexpr bool kTightenOdometry = false;
  if (kTightenOdometry) {
    constexpr double kOdomSigmaLinBase = 0.005;               // m
    constexpr double kOdomSigmaLinFrac = 0.02;                // × step length
    constexpr double kOdomSigmaYawBase = 0.3 * M_PI / 180.0;  // rad
    constexpr double kOdomSigmaYawFrac = 0.05;                // × |Δyaw|

    int n_tight = 0;
    std::vector<double> old_sig;
    for (auto &kv : links) {
      rtabmap::Link &lk = kv.second;
      if (lk.type() != rtabmap::Link::kNeighbor &&
          lk.type() != rtabmap::Link::kNeighborMerged) continue;
      cv::Mat inf = lk.infMatrix().clone();
      old_sig.push_back(std::sqrt(1.0 / inf.at<double>(0, 0)));
      const rtabmap::Transform &t = lk.transform();
      const double s_lin = kOdomSigmaLinBase + kOdomSigmaLinFrac * std::hypot(t.x(), t.y());
      const double s_yaw = kOdomSigmaYawBase + kOdomSigmaYawFrac * std::abs(t.theta());
      const int idx3[3] = {0, 1, 5};
      for (int a : idx3)
        for (int b : idx3) inf.at<double>(a, b) = 0.0;
      inf.at<double>(0, 0) = inf.at<double>(1, 1) = 1.0 / (s_lin * s_lin);
      inf.at<double>(5, 5) = 1.0 / (s_yaw * s_yaw);
      lk.setInfMatrix(inf);
      ++n_tight;
    }
    double old_med = 0.0;
    if (!old_sig.empty()) {
      std::nth_element(old_sig.begin(), old_sig.begin() + old_sig.size() / 2, old_sig.end());
      old_med = old_sig[old_sig.size() / 2];
    }
    printf("[odom] tightened %d neighbour links (DB σ_xy median %.1f mm)\n", n_tight, 1000.0 * old_med);
    add_metric("odom links: tightened %d  sigma_xy=%.1fmm+%.0f%%*step  sigma_yaw=%.2fdeg+%.0f%%*dyaw  (DB was %.1f mm)",
               n_tight, 1000.0 * kOdomSigmaLinBase, 100.0 * kOdomSigmaLinFrac,
               kOdomSigmaYawBase * 180.0 / M_PI, 100.0 * kOdomSigmaYawFrac, 1000.0 * old_med);
  } else {
    add_metric("odom links: DB default (tightening disabled)");
  }

  // Augment raw_landmark_links with bag detections.
  {
    auto bag_obs = load_bag_detections(parameters);
    if (!bag_obs.empty()) {
      int n_before = (int)raw_landmark_links.size();
      cv::Mat dummy_inf = cv::Mat::eye(6, 6, CV_64FC1);
      for (const auto &[node_id, id_tf] : bag_obs) {
        auto [tag_id, body_to_tag] = id_tf;
        rtabmap::Link lk(node_id, -tag_id,
                         rtabmap::Link::kLandmark, body_to_tag, dummy_inf);
        if (const double cy = camera_yaw_rad(); cy != 0.0) rotate_landmark_link(lk, cy);
        if (double odx, ody; camera_offset_m(odx, ody) && camera_offset_on_tags()) offset_landmark_link(lk, odx, ody);
        raw_landmark_links.insert({node_id, lk});
      }
      printf("[bag] raw_landmark_links: %d (DB) + %d (bag) = %d total\n",
             n_before, (int)bag_obs.size(), (int)raw_landmark_links.size());
    } else {
      printf("[bag] No bag observations — using DB detections only (%zu)\n",
             raw_landmark_links.size());
    }
  }

  // Print link type counts.
  auto count_links = [](const std::multimap<int, rtabmap::Link> &lks,
                        rtabmap::Link::Type t) {
    return std::count_if(lks.begin(), lks.end(),
      [t](const auto &kv){ return kv.second.type() == t; });
  };
  printf("DB link counts: neighbor=%ld  global_closure=%ld  local_closure=%ld  landmark=%ld\n",
         count_links(links, rtabmap::Link::kNeighbor),
         count_links(links, rtabmap::Link::kGlobalClosure),
         count_links(links, rtabmap::Link::kLocalSpaceClosure),
         count_links(links, rtabmap::Link::kLandmark));

  {
    std::set<int> tag_ids;
    for (const auto &kv : raw_landmark_links) tag_ids.insert(std::abs(kv.second.to()));
    auto f3 = parameters.find(rtabmap::Parameters::kRegForce3DoF());
    add_metric("db=%s  robot_nodes=%ld  force3DoF=%s",
               UFile::getName(rtabmap_database_path_).c_str(),
               std::count_if(optimizedPoses.begin(), optimizedPoses.end(),
                             [](const auto &kv) { return kv.first > 0; }),
               f3 != parameters.end() ? f3->second.c_str() : "unset");
    add_metric("links: neighbor=%ld global=%ld local=%ld landmark_obs=%zu (bag=%s) distinct_tags=%zu",
               count_links(links, rtabmap::Link::kNeighbor),
               count_links(links, rtabmap::Link::kGlobalClosure),
               count_links(links, rtabmap::Link::kLocalSpaceClosure),
               raw_landmark_links.size(),
               count_links(links, rtabmap::Link::kLandmark) < (long)raw_landmark_links.size() ? "yes" : "no",
               tag_ids.size());
  }

  // Print loop closure details.
  printf("\nLoop closures:\n");
  for (const auto &kv : links) {
    const rtabmap::Link &lk = kv.second;
    if (lk.type() == rtabmap::Link::kNeighbor  ||
        lk.type() == rtabmap::Link::kLandmark   ||
        lk.type() == rtabmap::Link::kPosePrior) continue;
    const rtabmap::Transform &t = lk.transform();
    Eigen::Matrix3f R = t.toEigen3f().linear();
    float yaw_deg = std::atan2(R(1,0), R(0,0)) * 180.f / M_PI;
    const char *type_str =
      lk.type() == rtabmap::Link::kGlobalClosure     ? "Global" :
      lk.type() == rtabmap::Link::kLocalSpaceClosure ? "LocalSpace" :
      lk.type() == rtabmap::Link::kUserClosure       ? "User" : "Other";
    printf("  [%s] %d → %d : Δtrans=%.3f m, Δyaw=%.1f°\n",
           type_str, lk.from(), lk.to(),
           std::sqrt(t.x()*t.x() + t.y()*t.y() + t.z()*t.z()), yaw_deg);
  }

  // Print initial per-tag position spread.
  {
    struct Obs { float x, y, z; };
    std::map<int, std::vector<Obs>> tag_obs;
    for (const auto &kv : raw_landmark_links) {
      const rtabmap::Link &lk = kv.second;
      auto it = optimizedPoses.find(lk.from());
      if (it == optimizedPoses.end()) continue;
      rtabmap::Transform wt = it->second * lk.transform();
      tag_obs[std::abs(lk.to())].push_back({wt.x(), wt.y(), wt.z()});
    }
    printf("\n--- AprilTag world positions (pre-GTSAM) ---\n");
    printf("  %4s  %5s  %8s  %8s  %8s  %8s\n", "Tag", "N", "MeanX", "MeanY", "MeanZ", "StdXYZ");
    for (auto &[tag_id, obs] : tag_obs) {
      int n = obs.size();
      float mx=0, my=0, mz=0;
      for (auto &o : obs) { mx+=o.x; my+=o.y; mz+=o.z; }
      mx/=n; my/=n; mz/=n;
      float sx=0, sy=0, sz=0;
      for (auto &o : obs) {
        sx+=(o.x-mx)*(o.x-mx); sy+=(o.y-my)*(o.y-my); sz+=(o.z-mz)*(o.z-mz);
      }
      printf("  %4d  %5d  %8.3f  %8.3f  %8.3f  %8.4f\n",
             tag_id, n, mx, my, mz,
             std::sqrt((sx+sy+sz)/(3.0f*n)));
    }
    printf("--------------------------------------------\n\n");
  }

  // ── GTSAM 3-pass re-optimization ─────────────────────────────────────
  // landmark_var_linear / landmark_var_angular: defined at the graph stage above.
  constexpr double prior_var_linear_base = 0.001;   // tighter: prior strength floored at ~3cm
  constexpr double prior_var_angular_base= 0.001;
  // 1 pass: at lin 0.2 / ang 999 the graph stage already solves this problem
  // (pass 1 moves robot nodes 0.0 mm on 09-29-2, 10-07-01, 10-07-03), and passes
  // 2-3 were no-ops even at 0.02.  Pass 1 is kept because it adds the per-tag
  // position priors and tag poses that the ICP rounds optimize against.
  constexpr int    n_reopt_passes        = 1;
  constexpr float  kMaxTagStd            = 0.45f;
  add_metric("gtsam config: landmark_var lin=%.4f ang=%.4f  prior_var base lin=%.4f ang=%.4f  max_tag_std=%.2f",
             landmark_var_linear, landmark_var_angular,
             prior_var_linear_base, prior_var_angular_base, kMaxTagStd);

  // Tag (negative-ID) poses from the last successful pass; seeds the ICP re-opt.
  std::map<int, rtabmap::Transform> tag_poses;

  {
    // base_links: odometry + loop closures only (no kLandmark).
    // We add kLandmark links per-pass so bag observations are included.
    std::multimap<int, rtabmap::Link> base_links;
    for (const auto &kv : links)
      if (kv.second.type() != rtabmap::Link::kLandmark)
        base_links.insert(kv);

    struct TagAccum {
      float tx=0,ty=0,tz=0, qx=0,qy=0,qz=0,qw=0; int n=0;
      std::vector<std::array<float,3>> pts;
    };

    for (int pass = 1; pass <= n_reopt_passes; ++pass) {
      printf("\n--- Re-optimization pass %d/%d ---\n", pass, n_reopt_passes);

      // Compute consensus tag world pose from current optimizedPoses.
      std::map<int, TagAccum> tag_accum;
      for (const auto &kv : raw_landmark_links) {
        const rtabmap::Link &lk = kv.second;
        auto it = optimizedPoses.find(lk.from());
        if (it == optimizedPoses.end()) continue;
        rtabmap::Transform wt = it->second * lk.transform();
        int tid = std::abs(lk.to());
        auto &a = tag_accum[tid];
        a.tx += wt.x(); a.ty += wt.y(); a.tz += wt.z();
        Eigen::Quaternionf q = wt.getQuaternionf();
        if (a.n > 0 && (q.x()*a.qx + q.y()*a.qy + q.z()*a.qz + q.w()*a.qw) < 0.f)
          q.coeffs() = -q.coeffs();
        a.qx += q.x(); a.qy += q.y(); a.qz += q.z(); a.qw += q.w();
        a.pts.push_back({wt.x(), wt.y(), wt.z()});
        a.n++;
      }

      std::map<int, rtabmap::Transform> tag_world_mean;
      std::map<int, float> tag_std;
      std::map<int, float> tag_std_xyz;
      for (auto &[tid, a] : tag_accum) {
        float inv  = 1.0f / a.n;
        float norm = std::sqrt(a.qx*a.qx + a.qy*a.qy + a.qz*a.qz + a.qw*a.qw);
        float mx = a.tx*inv, my = a.ty*inv, mz = a.tz*inv;
        tag_world_mean[tid] = rtabmap::Transform(
            mx, my, mz, a.qx/norm, a.qy/norm, a.qz/norm, a.qw/norm);
        float sx=0, sy=0, sz=0;
        for (auto &p : a.pts) {
          sx += (p[0]-mx)*(p[0]-mx);
          sy += (p[1]-my)*(p[1]-my);
          sz += (p[2]-mz)*(p[2]-mz);
        }
        tag_std[tid]     = std::sqrt((sx + sy) / (2.0f * a.n));
        tag_std_xyz[tid] = std::sqrt((sx + sy + sz) / (3.0f * a.n));
      }

      // Print per-tag std.
      printf("  Tag priors (std → action):\n  ");
      for (const auto &[tid, s] : tag_std) {
        if (s > kMaxTagStd)
          printf("%d(σ=%.3f→SKIP) ", tid, s);
        else
          printf("%d(σ=%.3f→v=%.4f) ", tid, s,
                 prior_var_linear_base + (double)(s*s));
      }
      printf("\n");

      // Build reopt_links = base + filtered kLandmark + kPosePrior per good tag.
      std::multimap<int, rtabmap::Link> reopt_links = base_links;

      cv::Mat lm_inf = cv::Mat::zeros(6, 6, CV_64FC1);
      lm_inf.at<double>(0,0) = lm_inf.at<double>(1,1) = lm_inf.at<double>(2,2) =
          1.0 / landmark_var_linear;
      lm_inf.at<double>(3,3) = lm_inf.at<double>(4,4) = lm_inf.at<double>(5,5) =
          1.0 / landmark_var_angular;

      int n_lm_added = 0, n_lm_skipped = 0;
      for (const auto &kv : raw_landmark_links) {
        const rtabmap::Link &lk = kv.second;
        int tid = std::abs(lk.to());
        float s = tag_std.count(tid) ? tag_std.at(tid) : 0.0f;
        if (s > kMaxTagStd) { ++n_lm_skipped; continue; }
        if (optimizedPoses.find(lk.from()) == optimizedPoses.end()) continue;
        reopt_links.insert({lk.from(),
            rtabmap::Link(lk.from(), lk.to(),
                          rtabmap::Link::kLandmark, lk.transform(), lm_inf)});
        ++n_lm_added;
      }

      int n_tag_priors = 0;
      for (const auto &[tid, mean] : tag_world_mean) {
        float s = tag_std.count(tid) ? tag_std.at(tid) : 0.0f;
        if (s > kMaxTagStd) continue;
        double var_lin = prior_var_linear_base  + (double)(s * s);
        double var_ang = prior_var_angular_base + (double)(s * s);
        cv::Mat tag_inf = cv::Mat::zeros(6, 6, CV_64FC1);
        tag_inf.at<double>(0,0) = tag_inf.at<double>(1,1) = tag_inf.at<double>(2,2) =
            1.0 / var_lin;
        tag_inf.at<double>(3,3) = tag_inf.at<double>(4,4) = tag_inf.at<double>(5,5) =
            1.0 / var_ang;
        reopt_links.insert({-tid,
            rtabmap::Link(-tid, -tid, rtabmap::Link::kPosePrior, mean, tag_inf)});
        ++n_tag_priors;
      }
      printf("  %d landmark links (%d skipped), %d tag priors\n",
             n_lm_added, n_lm_skipped, n_tag_priors);

      // Initial poses: robot nodes from optimizedPoses + accepted tag nodes.
      // getGraph(includeLandmarks=true) puts negative-ID tag poses into
      // optimizedPoses; we exclude them so GTSAM only sees nodes with edges.
      std::map<int, rtabmap::Transform> initial_poses;
      for (const auto &[nid, pose] : optimizedPoses)
        if (nid > 0) initial_poses[nid] = pose;
      for (const auto &[tid, mean] : tag_world_mean) {
        float s = tag_std.count(tid) ? tag_std.at(tid) : 0.0f;
        if (s <= kMaxTagStd) initial_poses[-tid] = mean;
      }

      int root_id = initial_poses.lower_bound(1)->first;
      rtabmap::ParametersMap opt_params = parameters;
      opt_params[rtabmap::Parameters::kOptimizerRobust()] = "true";
      rtabmap::Optimizer *opt = rtabmap::Optimizer::create(opt_params);
      cv::Mat out_cov;
      std::map<int, rtabmap::Transform> reoptPoses =
          opt->optimize(root_id, initial_poses, reopt_links, out_cov);
      delete opt;

      if (!reoptPoses.empty()) {
        // Measure change across robot nodes.
        double sum_trans = 0, sum_rot = 0; int n_moved = 0;
        std::vector<double> dt_vals, dr_vals;
        for (const auto &[nid, prev] : optimizedPoses) {
          if (nid < 0) continue;
          auto next_it = reoptPoses.find(nid);
          if (next_it == reoptPoses.end()) continue;
          rtabmap::Transform delta = prev.inverse() * next_it->second;
          float r, p, y; delta.getEulerAngles(r, p, y);
          double dt = delta.getNorm();
          double dr = std::sqrt((double)r*r + p*p + y*y) * 180.0 / M_PI;
          sum_trans += dt; sum_rot += dr; ++n_moved;
          dt_vals.push_back(dt); dr_vals.push_back(dr);
        }
        if (n_moved > 0) {
          double mean_t = sum_trans / n_moved, mean_r = sum_rot / n_moved;
          double var_t = 0, var_r = 0;
          for (int k = 0; k < n_moved; ++k) {
            var_t += (dt_vals[k]-mean_t)*(dt_vals[k]-mean_t);
            var_r += (dr_vals[k]-mean_r)*(dr_vals[k]-mean_r);
          }
          printf("  %d robot nodes: mean Δtrans=%.4f m (σ=%.4f), Δrot=%.2f° (σ=%.2f)\n",
                 n_moved, mean_t, std::sqrt(var_t/n_moved),
                 mean_r, std::sqrt(var_r/n_moved));
        }
        printf("  Pass %d done: %zu total poses (%zu robot)\n",
               pass, reoptPoses.size(),
               (size_t)std::count_if(reoptPoses.begin(), reoptPoses.end(),
                   [](const auto &kv){ return kv.first > 0; }));

        tag_poses.clear();
        for (const auto &[nid, pose] : reoptPoses) {
          if (nid > 0) optimizedPoses[nid] = pose;
          else         tag_poses[nid]      = pose;
        }
        links = reopt_links;

        // Recompute tag spread on updated poses.
        std::map<int, TagAccum> post_accum;
        for (const auto &kv : raw_landmark_links) {
          const rtabmap::Link &lk = kv.second;
          auto it2 = optimizedPoses.find(lk.from());
          if (it2 == optimizedPoses.end()) continue;
          rtabmap::Transform wt = it2->second * lk.transform();
          int tid = std::abs(lk.to());
          auto &a = post_accum[tid];
          a.tx += wt.x(); a.ty += wt.y(); a.tz += wt.z();
          a.pts.push_back({wt.x(), wt.y(), wt.z()});
          a.n++;
        }
        printf("  Tag StdXYZ (before → after):\n");
        printf("  %5s %5s  %8s  %8s  %8s\n", "Tag", "N", "Before", "After", "Delta");
        float sum_delta = 0.0f, sum_before = 0.0f, sum_after = 0.0f;
        float worst_after = 0.0f; int worst_tid = -1, n_shown = 0;
        for (auto &[tid, a] : post_accum) {
          float inv = 1.0f / a.n;
          float mx = a.tx*inv, my = a.ty*inv, mz = a.tz*inv;
          float sx=0, sy=0, sz=0;
          for (auto &p : a.pts) {
            sx += (p[0]-mx)*(p[0]-mx);
            sy += (p[1]-my)*(p[1]-my);
            sz += (p[2]-mz)*(p[2]-mz);
          }
          float after  = std::sqrt((sx+sy+sz)/(3.0f*a.n));
          float before = tag_std_xyz.count(tid) ? tag_std_xyz.at(tid) : after;
          printf("  %5d %5d  %8.4f  %8.4f  %+8.4f\n", tid, a.n, before, after, after-before);
          sum_delta += after - before;
          sum_before += before; sum_after += after;
          if (after > worst_after) { worst_after = after; worst_tid = tid; }
          ++n_shown;
        }
        add_metric("gtsam pass %d: tags_used=%d lm_links=%d (skipped %d)  tag_std_mean %.1f -> %.1f mm  worst tag %d %.1f mm  robot mean dmove=%.1f mm",
                   pass, n_tag_priors, n_lm_added, n_lm_skipped,
                   n_shown ? 1000.0 * sum_before / n_shown : 0.0,
                   n_shown ? 1000.0 * sum_after / n_shown : 0.0,
                   worst_tid, 1000.0 * worst_after,
                   n_moved ? 1000.0 * sum_trans / n_moved : 0.0);
        if (n_shown > 0)
          printf("  Mean StdXYZ change: %+.4f m (%s)\n",
                 sum_delta/n_shown,
                 sum_delta/n_shown < 0.0f ? "improved" : "worsened");
      } else {
        std::cerr << "  Pass " << pass << " failed, keeping previous poses\n";
        add_metric("gtsam pass %d: FAILED (kept previous poses)", pass);
        break;
      }
    }
  }

  // ── Scan-to-local-map ICP on top of the tag graph ─────────────────────
  clean_scans();
  refine_poses_with_local_map_icp(parameters, tag_poses);
  propagate_semantic_labels(optimizedPoses, "before manhattan");

  // ── Scan offset self-calibration (WC_CAMERA_OFFSET_CM=auto, default) ────
  // With the tag-graph poses, try scan offsets dx −5..+2, dy −2..+5 cm (base
  // link, 1 cm steps) and keep the one whose walls agree best across passes;
  // shift every cleaned scan by it.  Runs before Manhattan so the gate and the
  // pose scale (both decided from wall agreement) see correctly placed scans.
  // A constant scan yaw can't be found this way (Manhattan headings absorb it)
  // and doesn't change the map's shape, so it is left alone.
  // Lateral only by default: the forward/backward part (dx) trades off against
  // the pose scale in this agreement measure (walls seen driving toward vs
  // away from them move the same way under both).  Searching both picked dx
  // −3..−4 cm on all four recordings and then the scale step chose wrong or
  // not at all: GT error KP_02 21/36 → 37/60, R03_02 29/56 → 42/70, R03_03
  // 31/56 → 42/86 mm.  dy is +2..+3 cm on every recording and does not trade
  // off.  WC_CAMERA_OFFSET_CM=auto2d searches both (experimental).
  if (camera_offset_auto() && !per_scan_base_.empty()) {
    UTimer st;
    const char *oe = std::getenv("WC_CAMERA_OFFSET_CM");
    const bool search_dx = oe && std::string(oe) == "auto2d";
    auto first = optimizedPoses.lower_bound(1);
    const float cx = first != optimizedPoses.end() ? first->second.x() : 0.0f;
    const float cy = first != optimizedPoses.end() ? first->second.y() : 0.0f;
    double best = 1e18, a0 = 0.0;
    int bdx = 0, bdy = 0;
    for (int dx = search_dx ? -5 : 0; dx <= (search_dx ? 2 : 0); ++dx)
      for (int dy = -2; dy <= 5; ++dy) {
        const double a = cross_pass_agreement(optimizedPoses, 1.0, cx, cy, dx / 100.0f, dy / 100.0f);
        if (dx == 0 && dy == 0) a0 = a;
        if (a < best) { best = a; bdx = dx; bdy = dy; }
      }
    // apply only if clearly better than no offset (>= 2 % agreement)
    const bool apply = best < 0.98 * a0 && (bdx != 0 || bdy != 0);
    if (apply)
      for (auto &[nid, pts] : per_scan_base_)
        for (auto &p : pts) { p.x += bdx / 100.0f; p.y += bdy / 100.0f; }
    printf("[camera] scan offset self-calibration: %s (%d, %d) cm, cross-pass agreement %.2f -> %.2f mm (%.0f s)\n",
           apply ? "applied" : "kept 0 —", bdx, bdy, a0, best, st.ticks());
    add_metric("scan offset self-calibration (WC_CAMERA_OFFSET_CM=auto|auto2d): %s (%d, %d) cm  cross-pass agreement %.2f -> %.2f mm (grid dx %s, dy -2..5 cm)",
               apply ? "applied" : "not applied, best", bdx, bdy, a0, best, search_dx ? "-5..2" : "0");
  }

  // ── Wall-direction (Manhattan) heading priors ─────────────────────────
  // A single scan measures its wall directions without any pose (opposite
  // walls parallel within ~0.5° on 10-08-01).  In a rectilinear building each
  // scan's walls should line up with the building axes once its heading is
  // right, so the mismatch e = wrap90(yaw + wall_dir_scan - axis_world) is a
  // per-node heading-error measurement.  On 10-08-01 it tracks the GT heading
  // error (r = 0.65 per node, 0.86 smoothed over ~3–6 m); correcting by it cut
  // the p90 heading error 1.90° -> ~1.4°.  Single-node e is noisy (~1°), so it
  // goes in as a weak heading-only prior (σ = kMhSigmaDeg) and the odometry
  // links average it.  This fixes slow heading drift, e.g. the 2.5° slanted
  // wall / tapering room on 10-08-01.  Disable with env WC_MANHATTAN=0.
  {
    bool enabled = true;
    if (const char *e = std::getenv("WC_MANHATTAN")) enabled = std::atoi(e) != 0;
    // Per-node e is noisy (~1°); with raw e as targets (σ 3°, first run on
    // 10-08-01) ATE improved 10% but RPE1m worsened 7% and the slanted E3–I3
    // wall only went -2.0° -> -1.8°.  So the targets are now a running median
    // of e over kMhSmooth consecutive measured nodes (~3 m; GT corr 0.86 when
    // smoothed vs 0.65 raw), which carries only the slow drift, and σ can be
    // tighter.  Env WC_MANHATTAN_SIGMA / WC_MANHATTAN_SMOOTH override.
    double kMhSigmaDeg = 2.0;              // per-node heading prior σ
    int    kMhSmooth   = 31;               // running-median window (measured nodes), 1 = raw
    if (const char *e = std::getenv("WC_MANHATTAN_SIGMA"))  kMhSigmaDeg = std::atof(e);
    if (const char *e = std::getenv("WC_MANHATTAN_SMOOTH")) kMhSmooth = std::max(1, std::atoi(e));
    constexpr double kMhMaxErrDeg = 8.0;   // larger mismatch → not a Manhattan wall view, skip
    constexpr double kMhMinCoh    = 0.5;   // coherence of the scan's wall directions
    constexpr int    kMhMinPts    = 500;
    constexpr float  kMhRes       = 0.025f;

    // Dominant wall direction (rad, mod 90°, in (-45°, 45°]) and coherence of
    // a 2D point set: gradient directions of a small hit image, circular mean
    // of 4·phi weighted by gradient magnitude.
    auto dominant_dir = [](const std::vector<cv::Point2f> &xy, float res, double &coh) -> double {
      coh = 0.0;
      if (xy.size() < 10) return 0.0;
      float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
      for (const auto &p : xy) { x0 = std::min(x0, p.x); y0 = std::min(y0, p.y); x1 = std::max(x1, p.x); y1 = std::max(y1, p.y); }
      const int W = (int)((x1 - x0) / res) + 5, H = (int)((y1 - y0) / res) + 5;
      if ((double)W * H > 4e6) return 0.0;
      cv::Mat img(H, W, CV_32F, cv::Scalar(0));
      for (const auto &p : xy) img.at<float>((int)((p.y - y0) / res) + 2, (int)((p.x - x0) / res) + 2) += 1.0f;
      cv::min(img, cv::Scalar(10.0), img);
      cv::GaussianBlur(img, img, cv::Size(5, 5), 0);
      cv::Mat gx, gy;
      cv::Sobel(img, gx, CV_32F, 1, 0, 3);
      cv::Sobel(img, gy, CV_32F, 0, 1, 3);
      double s = 0, c = 0, wsum = 0;
      for (int r = 0; r < H; ++r)
        for (int k = 0; k < W; ++k) {
          const double a = gx.at<float>(r, k), b = gy.at<float>(r, k), m = std::hypot(a, b);
          if (m < 1e-3) continue;
          const double ph = std::atan2(b, a);
          s += m * std::sin(4 * ph); c += m * std::cos(4 * ph); wsum += m;
        }
      if (wsum <= 0) return 0.0;
      coh = std::hypot(s, c) / wsum;
      return 0.25 * std::atan2(s, c);
    };
    auto wrap90 = [](double a) { const double q = M_PI / 2; a = std::fmod(a + q / 2, q); if (a < 0) a += q; return a - q / 2; };

    // Semantic filter (env WC_SEM_MANHATTAN=0 disables): wall directions are
    // measured without furniture / dynamic / other points (desks and chairs
    // at an angle, people), whose edges otherwise vote for a wrong wall
    // direction.  Unlabelled points are kept (most are walls).
    bool mh_sem = semantic_;
    if (const char *e = std::getenv("WC_SEM_MANHATTAN")) mh_sem = mh_sem && std::atoi(e) != 0;
    size_t mh_sem_skipped = 0, mh_sem_total = 0;
    auto mh_keep = [&](int nid, size_t k) {
      if (!mh_sem) return true;
      auto it = per_scan_sem_.find(nid);
      if (it == per_scan_sem_.end() || k >= it->second.size()) return true;
      const uint8_t g = it->second[k];
      return !(g == kSemFurniture || g == kSemDynamic || g == kSemOther);
    };
    if (!enabled) {
      add_metric("manhattan heading priors: off (WC_MANHATTAN=0)");
    } else {
      // Building axis from all wall-band points at the current poses.
      std::vector<cv::Point2f> world;
      for (const auto &[nid, pts] : per_scan_base_) {
        auto pit = optimizedPoses.find(nid);
        if (pit == optimizedPoses.end()) continue;
        const Eigen::Affine3f T = pit->second.toEigen3f();
        for (size_t k = 0; k < pts.size(); k += 20) {
          const auto &p = pts[k];
          if (p.z < 0.10f || p.z > 1.00f) continue;
          if (!mh_keep(nid, k)) continue;
          const Eigen::Vector3f w = T * Eigen::Vector3f(p.x, p.y, p.z);
          world.emplace_back(w.x(), w.y());
        }
      }
      double coh_w = 0.0;
      const double axis = dominant_dir(world, 0.05f, coh_w);

      // Per-node mismatch → heading prior.
      // Tag priors (kPosePrior on -tid) were never applied before (DB has
      // Optimizer/PriorsIgnored=true).  They can't simply be dropped: GTSAM
      // finds each landmark through a link keyed by its id, and that prior is
      // the only one.  So keep them but zero their position weight (no pull),
      // keeping their angular part so landmarks stay set up exactly as before
      // (tag orientation is decoupled anyway: landmark links have ang var 999).
      std::multimap<int, rtabmap::Link> mh_links;
      for (const auto &kv : links) {
        if (kv.second.type() == rtabmap::Link::kPosePrior && kv.second.from() < 0) {
          rtabmap::Link lk = kv.second;
          cv::Mat inf = lk.infMatrix().clone();
          inf.at<double>(0, 0) = inf.at<double>(1, 1) = inf.at<double>(2, 2) = 1e-6;
          lk.setInfMatrix(inf);
          mh_links.insert({kv.first, lk});
        } else {
          mh_links.insert(kv);
        }
      }
      std::vector<double> e_before;
      int n_prior = 0, n_lowcoh = 0, n_far = 0;
      std::vector<std::pair<int, double>> meas;   // (node id, e) of usable scans, node-ID order
      std::vector<cv::Point2f> xy;
      for (const auto &[nid, pts] : per_scan_base_) {
        auto pit = optimizedPoses.find(nid);
        if (pit == optimizedPoses.end()) continue;
        xy.clear();
        for (size_t k = 0; k < pts.size(); ++k) {
          const auto &p = pts[k];
          if (p.z < 0.10f || p.z > 1.00f) continue;
          ++mh_sem_total;
          if (!mh_keep(nid, k)) { ++mh_sem_skipped; continue; }
          xy.emplace_back(p.x, p.y);
        }
        if ((int)xy.size() < kMhMinPts) continue;
        double coh = 0.0;
        const double dir = dominant_dir(xy, kMhRes, coh);
        if (coh < kMhMinCoh) { ++n_lowcoh; continue; }
        const rtabmap::Transform &P = pit->second;
        const double e = wrap90(P.theta() + dir - axis);
        if (std::abs(e) > kMhMaxErrDeg * M_PI / 180.0) { ++n_far; continue; }
        e_before.push_back(std::abs(e) * 180.0 / M_PI);
        meas.push_back({nid, e});
      }
      // Smoothed targets: running median of e over kMhSmooth measured nodes
      // (node-ID order ≈ path order), so each prior carries the slow drift
      // around it, not its own scan's noise.
      for (size_t k = 0; k < meas.size(); ++k) {
        const int h = kMhSmooth / 2;
        const size_t a = k > (size_t)h ? k - h : 0, b = std::min(meas.size(), k + h + 1);
        std::vector<double> win;
        for (size_t j = a; j < b; ++j) win.push_back(meas[j].second);
        std::nth_element(win.begin(), win.begin() + win.size() / 2, win.end());
        const double e_s = win[win.size() / 2];
        const rtabmap::Transform &P = optimizedPoses.at(meas[k].first);
        cv::Mat inf = cv::Mat::zeros(6, 6, CV_64FC1);
        inf.at<double>(0, 0) = inf.at<double>(1, 1) = 1.0 / 100.0;      // x, y: σ 10 m (gauge only)
        inf.at<double>(2, 2) = inf.at<double>(3, 3) = inf.at<double>(4, 4) = 1.0 / 100.0;
        const double s = kMhSigmaDeg * M_PI / 180.0;
        inf.at<double>(5, 5) = 1.0 / (s * s);
        mh_links.insert({meas[k].first, rtabmap::Link(meas[k].first, meas[k].first, rtabmap::Link::kPosePrior,
                                            rtabmap::Transform(P.x(), P.y(), 0.0f, 0.0f, 0.0f, (float)(P.theta() - e_s)), inf)});
        ++n_prior;
      }

      std::set<int> referenced;
      for (const auto &kv : mh_links) { referenced.insert(kv.second.from()); referenced.insert(kv.second.to()); }
      std::map<int, rtabmap::Transform> initial;
      for (const auto &[nid, pose] : optimizedPoses) if (nid > 0 || referenced.count(nid)) initial[nid] = pose;
      for (const auto &[nid, pose] : tag_poses) if (referenced.count(nid)) initial[nid] = pose;

      rtabmap::ParametersMap opt_params = parameters;
      opt_params[rtabmap::Parameters::kOptimizerRobust()] = "true";
      opt_params[rtabmap::Parameters::kOptimizerPriorsIgnored()] = "false";  // DB has true → priors would be dropped
      // Solve with a link set, then re-anchor: with heading priors on, the
      // optimizer no longer holds the root, and the whole solution drifted
      // ~8 cm / 1° (10-08-01, 10-12-01).  Move it back rigidly so the first
      // node keeps its pose from before this stage (= the live map frame).
      // The ground-truth link is initial_pose (GT pose at the first node) ×
      // inverse(first node pose), which needs the first node where the live
      // graph had it.
      const int root = initial.lower_bound(1)->first;
      double anchor_mm = 0.0, anchor_deg = 0.0;
      auto solve = [&](const std::multimap<int, rtabmap::Link> &lk) {
        rtabmap::Optimizer *opt = rtabmap::Optimizer::create(opt_params);
        cv::Mat cov;
        std::map<int, rtabmap::Transform> out = opt->optimize(root, initial, lk, cov);
        delete opt;
        auto before = optimizedPoses.find(root);
        auto after = out.find(root);
        if (before != optimizedPoses.end() && after != out.end()) {
          const rtabmap::Transform A = before->second * after->second.inverse();
          anchor_mm = 1000.0 * std::hypot(A.x(), A.y());
          anchor_deg = A.theta() * 180.0 / M_PI;
          for (auto &kv : out) kv.second = A * kv.second;
        }
        return out;
      };
      std::map<int, rtabmap::Transform> np = n_prior > 0 ? solve(mh_links) : std::map<int, rtabmap::Transform>();

      // ── Manhattan gate (env WC_MANHATTAN_GATE, mm; 0 = off) ──────────────
      // The priors assume every wall is on the building axis.  A wall a little
      // off it (KP_01: the interior hallway wall, ~1°) seen alone by one close
      // pass makes that pass's heading "corrected" by the wall's own angle: on
      // KP_01 t 480–520 s the pass went from +1/−21 mm to −65/−82 mm vs ground
      // truth and the hallway wall split into two lines.  Check without
      // ground truth: per kGateChunkS of driving, the median distance of the
      // chunk's wall-band points to OTHER passes' points (>= kGateSepS away),
      // before vs after.  Where it got worse by > the gate, drop that chunk's
      // priors and re-solve.  Offline on the frozen runs the change in this
      // agreement tracks the change in GT error (corr +0.70 KP_01, +0.46
      // KP_02); > 5 mm flags exactly KP_01's 480 and 500 s chunks (+23 / +14
      // mm; GT +47 / +58 mm) and nothing on KP_02, whose drift fixes improve
      // agreement (e.g. 420 s: −40 mm, GT −86 mm).
      double kMhGateMm = 5.0;
      if (const char *e = std::getenv("WC_MANHATTAN_GATE")) kMhGateMm = std::atof(e);
      std::string gate_note = "off (WC_MANHATTAN_GATE=0)";
      if (!np.empty() && kMhGateMm > 0.0) {
        constexpr double kGateChunkS = 20.0, kGateSepS = 30.0;
        constexpr float  kGateMaxD = 0.15f, kGateMaxR = 2.0f;
        constexpr int    kGateStride = 8, kGateMinPts = 200;
        std::map<int, double> stamp;
        double t0 = 1e18, t1 = -1e18;
        for (const auto &[nid, pts] : per_scan_base_) {
          auto nit = nodes.find(nid);
          if (nit == nodes.end()) continue;
          stamp[nid] = nit->second.getStamp();
          t0 = std::min(t0, stamp[nid]); t1 = std::max(t1, stamp[nid]);
        }
        const int n_chunks = (int)((t1 - t0) / kGateChunkS) + 1;
        // chunk -> median distance (mm) to other passes, under `poses`
        auto agreement = [&](const std::map<int, rtabmap::Transform> &poses) {
          std::vector<Eigen::Vector3f> W;
          std::vector<float> Tm;
          for (const auto &[nid, pts] : per_scan_base_) {
            auto pit = poses.find(nid);
            auto sit = stamp.find(nid);
            if (pit == poses.end() || sit == stamp.end()) continue;
            const Eigen::Affine3f T = pit->second.toEigen3f();
            const float t = (float)(sit->second - t0);
            for (size_t k = 0; k < pts.size(); k += kGateStride) {
              const auto &p = pts[k];
              if (p.z < 0.10f || p.z > 1.00f || std::hypot(p.x, p.y) > kGateMaxR) continue;
              W.push_back(T * Eigen::Vector3f(p.x, p.y, p.z));
              Tm.push_back(t);
            }
          }
          std::map<int, double> out;
          for (int c = 0; c < n_chunks; ++c) {
            const float c0 = (float)(c * kGateChunkS), c1 = c0 + (float)kGateChunkS, cm = c0 + (float)kGateChunkS / 2;
            pcl::PointCloud<pcl::PointXYZ>::Ptr Q(new pcl::PointCloud<pcl::PointXYZ>), O(new pcl::PointCloud<pcl::PointXYZ>);
            Eigen::Vector3f lo(1e9f, 1e9f, 1e9f), hi(-1e9f, -1e9f, -1e9f);
            for (size_t i = 0; i < W.size(); ++i)
              if (Tm[i] >= c0 && Tm[i] < c1) {
                Q->push_back(pcl::PointXYZ(W[i].x(), W[i].y(), W[i].z()));
                lo = lo.cwiseMin(W[i]); hi = hi.cwiseMax(W[i]);
              }
            if ((int)Q->size() < kGateMinPts) continue;
            lo.array() -= kGateMaxD; hi.array() += kGateMaxD;
            for (size_t i = 0; i < W.size(); ++i)
              if (std::abs(Tm[i] - cm) >= (float)(kGateChunkS / 2 + kGateSepS) &&
                  (W[i].array() >= lo.array()).all() && (W[i].array() <= hi.array()).all())
                O->push_back(pcl::PointXYZ(W[i].x(), W[i].y(), W[i].z()));
            if ((int)O->size() < kGateMinPts) continue;
            pcl::KdTreeFLANN<pcl::PointXYZ> kd;
            kd.setInputCloud(O);
            pcl::Indices nn(1);
            std::vector<float> d2(1), d;
            for (const auto &q : Q->points)
              if (kd.nearestKSearch(q, 1, nn, d2) > 0 && d2[0] <= kGateMaxD * kGateMaxD) d.push_back(std::sqrt(d2[0]));
            if (d.size() < 100) continue;
            std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
            out[c] = 1000.0 * d[d.size() / 2];
          }
          return out;
        };
        const auto ag_pre = agreement(optimizedPoses), ag_post = agreement(np);
        std::set<int> flagged;
        std::string flagged_s;
        for (const auto &[c, pre] : ag_pre) {
          auto it = ag_post.find(c);
          if (it == ag_post.end() || it->second - pre <= kMhGateMm) continue;
          flagged.insert(c);
          char b[96];
          std::snprintf(b, sizeof b, "%s%.0f-%.0f s %.1f->%.1f mm", flagged_s.empty() ? "" : ", ",
                        c * kGateChunkS, (c + 1) * kGateChunkS, pre, it->second);
          flagged_s += b;
        }
        if (flagged.empty()) {
          char b[160];
          std::snprintf(b, sizeof b, "no chunk worse by > %.1f mm (%zu chunks compared)", kMhGateMm, ag_pre.size());
          gate_note = b;
        } else {
          // Flagged chunks get HOLD priors: same σ, target = the node's heading
          // before this stage (the tag graph's).  Dropping them instead left
          // the nodes free and the neighbours' biased priors rotated them
          // anyway (KP_01: −65/−82 → only −63/−72 mm).  Chunks that agree
          // worse than before after a re-solve are added, up to 3 rounds.
          auto build = [&](const std::set<int> &hold, int &n_hold) {
            std::multimap<int, rtabmap::Link> out;
            n_hold = 0;
            for (const auto &kv : mh_links) {
              const auto &lk = kv.second;
              if (lk.type() == rtabmap::Link::kPosePrior && lk.from() > 0 && lk.from() == lk.to()) {
                auto sit = stamp.find(lk.from());
                auto pit = optimizedPoses.find(lk.from());
                if (sit != stamp.end() && pit != optimizedPoses.end() && hold.count((int)((sit->second - t0) / kGateChunkS))) {
                  const rtabmap::Transform &P = pit->second;
                  out.insert({kv.first, rtabmap::Link(lk.from(), lk.to(), rtabmap::Link::kPosePrior,
                                                      rtabmap::Transform(P.x(), P.y(), 0.0f, 0.0f, 0.0f, P.theta()), lk.infMatrix())});
                  ++n_hold;
                  continue;
                }
              }
              out.insert(kv);
            }
            return out;
          };
          std::map<int, rtabmap::Transform> cur;
          std::multimap<int, rtabmap::Link> cur_links;
          std::map<int, double> ag_cur;
          int n_hold = 0, rounds = 0;
          std::set<int> fresh = flagged;
          for (; rounds < 3 && !fresh.empty(); ++rounds) {
            int nh = 0;
            auto lk = build(flagged, nh);
            auto np2 = solve(lk);
            if (np2.empty()) break;
            cur.swap(np2); cur_links.swap(lk); n_hold = nh;
            ag_cur = agreement(cur);
            fresh.clear();
            for (const auto &[c, pre] : ag_pre) {
              auto it = ag_cur.find(c);
              if (it != ag_cur.end() && it->second - pre > kMhGateMm && !flagged.count(c)) { fresh.insert(c); flagged.insert(c); }
            }
          }
          if (!cur.empty()) {
            std::string held_s;
            for (int c : flagged) {
              const auto ip = ag_pre.find(c);
              const auto ic = ag_cur.find(c);
              char b[80];
              std::snprintf(b, sizeof b, "%s%.0f s %.1f->%.1f", held_s.empty() ? "" : ", ", c * kGateChunkS,
                            ip != ag_pre.end() ? ip->second : -1.0, ic != ag_cur.end() ? ic->second : -1.0);
              held_s += b;
            }
            np.swap(cur);
            mh_links.swap(cur_links);
            gate_note = "held " + std::to_string(n_hold) + " priors at their pre-Manhattan heading in " + std::to_string(flagged.size()) +
                        " chunks (" + std::to_string(rounds) + " rounds).  First flagged: " + flagged_s +
                        ".  Agreement before Manhattan -> final (mm): " + held_s;
          } else {
            gate_note = "re-solve with hold priors FAILED, kept the full solution (" + flagged_s + ")";
          }
        }
        printf("[manhattan] gate (%.1f mm): %s\n", kMhGateMm, gate_note.c_str());
      }

      if (np.empty()) {
        add_metric("manhattan heading priors: %s (kept previous poses)", n_prior ? "re-opt FAILED" : "no usable scans");
      } else {
        add_metric("manhattan re-anchor: first node %d held at its previous pose (solution moved back %.1f mm / %.2f deg)",
                   root, anchor_mm, anchor_deg);
        add_metric("manhattan gate (WC_MANHATTAN_GATE=%.1f mm): %s", kMhGateMm, gate_note.c_str());
        // Keep a copy of the poses before Manhattan for the keep/reject decision below.
        const std::map<int, rtabmap::Transform> pre_poses = optimizedPoses, pre_tags = tag_poses;
        const WallThickness wt_pre = wall_thickness(optimizedPoses);
        double sum_t = 0, max_t = 0, sum_r = 0; int n_moved = 0;
        for (const auto &[nid, pose] : np) {
          if (nid > 0) {
            auto pit = optimizedPoses.find(nid);
            if (pit != optimizedPoses.end()) {
              const rtabmap::Transform d = pit->second.inverse() * pose;
              const double dt = std::hypot(d.x(), d.y());
              sum_t += dt; max_t = std::max(max_t, dt); sum_r += std::abs(d.theta()); ++n_moved;
            }
            optimizedPoses[nid] = pose;
          } else {
            tag_poses[nid] = pose;
          }
        }
        // Mismatch after, same nodes/criteria (diagnostic only).
        std::vector<double> e_after;
        for (const auto &[nid, pts] : per_scan_base_) {
          auto pit = optimizedPoses.find(nid);
          if (pit == optimizedPoses.end()) continue;
          xy.clear();
          for (size_t k = 0; k < pts.size(); ++k)
            if (pts[k].z >= 0.10f && pts[k].z <= 1.00f && mh_keep(nid, k)) xy.emplace_back(pts[k].x, pts[k].y);
          if ((int)xy.size() < kMhMinPts) continue;
          double coh = 0.0;
          const double dir = dominant_dir(xy, kMhRes, coh);
          if (coh < kMhMinCoh) continue;
          const double e = wrap90(pit->second.theta() + dir - axis);
          if (std::abs(e) <= kMhMaxErrDeg * M_PI / 180.0) e_after.push_back(std::abs(e) * 180.0 / M_PI);
        }
        auto med = [](std::vector<double> v) { if (v.empty()) return 0.0; std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end()); return v[v.size() / 2]; };
        printf("[manhattan] axis %.2f deg (coh %.2f): %d heading priors (σ %.1f deg), skipped %d low-coherence, %d >%.0f deg; |e| median %.2f -> %.2f deg; moved mean %.1f mm / %.2f deg, max %.1f mm\n",
               axis * 180 / M_PI, coh_w, n_prior, kMhSigmaDeg, n_lowcoh, n_far, kMhMaxErrDeg, med(e_before), med(e_after),
               n_moved ? 1000 * sum_t / n_moved : 0.0, n_moved ? sum_r / n_moved * 180 / M_PI : 0.0, 1000 * max_t);
        add_metric("manhattan heading priors: axis %.2f deg (coh %.2f)  %d priors σ=%.1f deg, smoothed over %d nodes (skipped %d low-coh, %d >%.0f deg)  wall mismatch |e| median %.2f -> %.2f deg  moved mean %.1f mm / %.2f deg, max %.1f mm",
                   axis * 180 / M_PI, coh_w, n_prior, kMhSigmaDeg, kMhSmooth, n_lowcoh, n_far, kMhMaxErrDeg, med(e_before), med(e_after),
                   n_moved ? 1000 * sum_t / n_moved : 0.0, n_moved ? sum_r / n_moved * 180 / M_PI : 0.0, 1000 * max_t);
        add_metric("manhattan semantic filter: %s  (%.1f%% of wall-band points skipped as furniture/dynamic/other; WC_SEM_MANHATTAN)",
                   mh_sem ? "on" : "off", 100.0 * mh_sem_skipped / std::max<size_t>(1, mh_sem_total));

        // ── Keep or reject the Manhattan solution (no ground truth) ─────────
        // Manhattan only pays off when there is real heading drift to remove.
        // With the pose scale fixed (1.008), GT error of the poses before vs
        // after Manhattan: KP_02 35/97 → 23/39 mm (drift up to 7°: essential),
        // but KP_01 18/35 → 23/41, R03_02 29/50 → 36/63, R03_03 30/52 → 32/54
        // (it adds ~1–2° of heading noise by squaring walls that aren't).
        // Keep it only if (a) walls agree clearly better across passes after
        // it — global wall spread p90 at least WC_MANHATTAN_KEEP_GAIN (0.10)
        // lower (KP_02 −21 %; KP_01 +18 %, R03_02 +2 %, R03_03 −9 %) — and
        // (b) its own objective improved: the median wall mismatch |e| went
        // down (R03_02 0.90 → 2.58°, R03_03 1.10 → 1.47°: did not converge).
        // Otherwise the poses from before Manhattan are kept.  Env
        // WC_MANHATTAN_DECIDE=0 always keeps it.
        {
          double keep_gain = 0.10;
          if (const char *e = std::getenv("WC_MANHATTAN_KEEP_GAIN")) keep_gain = std::atof(e);
          bool decide = true;
          if (const char *e = std::getenv("WC_MANHATTAN_DECIDE")) decide = std::atoi(e) != 0;
          const WallThickness wt_post = wall_thickness(optimizedPoses);
          const bool walls_better = wt_pre.n == 0 || wt_post.n == 0 ||
                                    wt_post.global_p90_mm <= (1.0 - keep_gain) * wt_pre.global_p90_mm;
          const bool mismatch_better = med(e_after) < med(e_before);
          const bool keep = !decide || (walls_better && mismatch_better);
          char why[256];
          std::snprintf(why, sizeof why, "wall spread global p90 %.1f -> %.1f mm (%+.0f%%, needs <= %+.0f%%), wall mismatch |e| %.2f -> %.2f deg",
                        wt_pre.global_p90_mm, wt_post.global_p90_mm,
                        wt_pre.global_p90_mm > 0 ? 100.0 * (wt_post.global_p90_mm / wt_pre.global_p90_mm - 1.0) : 0.0,
                        -100.0 * keep_gain, med(e_before), med(e_after));
          printf("[manhattan] decision: %s — %s\n", keep ? "KEEP" : "REJECT (poses from before Manhattan kept)", why);
          add_metric("manhattan decision (WC_MANHATTAN_DECIDE / WC_MANHATTAN_KEEP_GAIN): %s — %s",
                     !decide ? "kept (decision off)" : keep ? "kept" : "REJECTED, poses from before Manhattan kept", why);
          if (keep) {
            links = mh_links;
          } else {
            report_wall_thickness("manhattan rejected", optimizedPoses);   // dumps poses_manhattan_rejected.csv
            optimizedPoses = pre_poses;
            tag_poses = pre_tags;
          }
        }
        report_wall_thickness("manhattan", optimizedPoses);   // also dumps poses_manhattan.csv (poses used from here on)
      }
    }
  }

  // ── Pose scale (env WC_POSE_SCALE: a number (default 1.008) | auto | 1 = off) ──
  // DEFAULT IS A FIXED 1.008.  The automatic estimate below (auto) is off by up
  // to ~±1 % and overshoots are costly: KP_01 chose 1.015 / 1.020 → GT error
  // 39/59, 55/78 mm vs 30/52 unscaled; R03_03 with the KP scan offset chose
  // 0.995.  Applying fixed scales to the post-Manhattan poses of 12 runs
  // (4 recordings x 3 scan offsets), 1.008 never hurt and helped all: mean
  // median GT error 37 → 28 mm (KP_02 36/60 → 23/38, KP_01 30/52 → 23/42,
  // R03_02 49/74 → 35/59, R03_03 33/68 → 31/56).  The needed scale is
  // 1.006–1.013 per recording — a chair/setup calibration constant; re-check
  // it when new ground-truth recordings come in.
  // Wheel odometry under-reads distance (KP_01 / KP_02: 0.974 / 0.977 of the
  // ground-truth path over 5 s windows) and the tag links (variance 0.2 m) do
  // not pull the scale back, so the whole map comes out 0.6–1.1 % small: a
  // similarity fit to ground truth needs scale 1.0062 / 1.0114 and then the
  // pose error drops 30/53 → 22/41 and 37/60 → 21/36 mm.  The scans are true
  // scale (depth scale 1.00 against GT), so a shrunk trajectory makes passes
  // far apart disagree on the same wall.  Without ground truth: scale the node
  // positions about the first node and pick, conservatively, a scale whose
  // walls agree best across passes (rule below).  Applied only if it beats 1.0
  // by >= 1 % in agreement.  A fixed odometry correction instead
  // (WC_ODOM_SCALE=1.02) helped KP_02 but made KP_01 worse (30/53 → 40/63 mm):
  // the error is per recording, not a constant of the chair.
  if (!std::getenv("WC_POSES_CSV")) {
    // Default 1.0 since the tag distance scale (WC_TAG_SCALE) fixes the map
    // scale at its source; WC_POSE_SCALE=1.008 was the earlier compensation.
    std::string mode = "1";
    if (const char *e = std::getenv("WC_POSE_SCALE")) mode = e;
    double scale = 1.0;
    std::string note;
    auto first = optimizedPoses.lower_bound(1);
    if (first != optimizedPoses.end() && mode != "1" && mode != "off") {
      const float cx = first->second.x(), cy = first->second.y();
      if (mode == "auto") {
        UTimer st;
        std::vector<std::pair<double, double>> res;
        for (double s = 0.985; s <= 1.0301; s += 0.005) res.push_back({s, cross_pass_agreement(optimizedPoses, s, cx, cy)});
        // Conservative choice: of the scales within 1 % of the best agreement,
        // the one closest to 1.0.  The agreement curve has a broad, slightly
        // expansion-biased bottom: on KP_02 it keeps improving to 1.020 (6.90
        // mm) while the wall offset against the GT reference map is lowest at
        // 1.010 (16.4 mm; 1.000: 19.8, 1.015: 19.4, 1.020: 24.5) and the GT
        // similarity fit says 1.0114 — the parabola minimum (1.0173) overshot.
        // KP_01's curve is flat from 1.000 to 1.030, so this keeps 1.0 there.
        const double a_min = std::min_element(res.begin(), res.end(), [](const auto &a, const auto &b) { return a.second < b.second; })->second;
        double s_best = 1.0, d_best = 1e9;
        for (const auto &[s, a] : res)
          if (a <= 1.01 * a_min && std::abs(s - 1.0) < d_best) { d_best = std::abs(s - 1.0); s_best = s; }
        const double a1 = std::find_if(res.begin(), res.end(), [](const auto &p) { return std::abs(p.first - 1.0) < 1e-6; })->second;
        const double ab = cross_pass_agreement(optimizedPoses, s_best, cx, cy);
        std::string curve;
        for (const auto &[s, a] : res) { char b[32]; std::snprintf(b, sizeof b, "%s%.3f:%.2f", curve.empty() ? "" : " ", s, a); curve += b; }
        char b[256];
        if (ab < 0.99 * a1) {
          scale = s_best;
          std::snprintf(b, sizeof b, "auto: %.4f (cross-pass agreement %.2f -> %.2f mm; %.0f s) [", scale, a1, ab, st.ticks());
        } else {
          std::snprintf(b, sizeof b, "auto: kept 1.0 (best %.4f only %.2f vs %.2f mm; %.0f s) [", s_best, ab, a1, st.ticks());
        }
        note = std::string(b) + curve + "]";
      } else {
        scale = std::atof(mode.c_str());
        if (!(scale > 0.9 && scale < 1.1)) { note = "invalid WC_POSE_SCALE '" + mode + "', kept 1.0"; scale = 1.0; }
        else note = std::getenv("WC_POSE_SCALE") ? "fixed (WC_POSE_SCALE)" : "fixed default (setup calibration from KP_01, KP_02, R03_02, R03_03 vs GT)";
      }
      if (scale != 1.0) {
        for (auto &[nid, P] : optimizedPoses) {
          float r, p, y;
          P.getEulerAngles(r, p, y);
          P = rtabmap::Transform((float)(cx + scale * (P.x() - cx)), (float)(cy + scale * (P.y() - cy)), P.z(), r, p, y);
        }
        for (auto &[tid, P] : tag_poses) {
          float r, p, y;
          P.getEulerAngles(r, p, y);
          P = rtabmap::Transform((float)(cx + scale * (P.x() - cx)), (float)(cy + scale * (P.y() - cy)), P.z(), r, p, y);
        }
        report_wall_thickness("pose scale", optimizedPoses);
      }
    } else {
      note = "off (WC_POSE_SCALE=1)";
    }
    printf("[scale] pose scale %.4f — %s\n", scale, note.c_str());
    add_metric("pose scale (WC_POSE_SCALE=auto|1|<s>): %.4f — %s", scale, note.c_str());
  }

  // ── Pose override (env WC_POSES_CSV) ──────────────────────────────────
  // Replace every node's pose by an external trajectory (CSV t,x,y,yaw of
  // base_link, e.g. calibrated ground truth), interpolated at the node stamp;
  // nodes with no pose within 0.1 s are dropped.  Env WC_POSES_MAX_TURN (deg/s,
  // default 0 = off) also drops scans taken while turning faster than that
  // (rotation/timing errors grow with turn rate).  For building a reference
  // map from ground truth; all pose stages above are then irrelevant.
  if (const char *pcsv = std::getenv("WC_POSES_CSV")) {
    std::ifstream f(pcsv);
    std::vector<std::array<double, 4>> tr;
    std::string line;
    std::getline(f, line);  // header
    while (std::getline(f, line)) {
      std::array<double, 4> r{};
      if (std::sscanf(line.c_str(), "%lf,%lf,%lf,%lf", &r[0], &r[1], &r[2], &r[3]) == 4) tr.push_back(r);
    }
    std::sort(tr.begin(), tr.end(), [](const auto &a, const auto &b) { return a[0] < b[0]; });
    for (size_t i = 1; i < tr.size(); ++i)   // unwrap yaw
      tr[i][3] = tr[i - 1][3] + std::atan2(std::sin(tr[i][3] - tr[i - 1][3]), std::cos(tr[i][3] - tr[i - 1][3]));
    double max_turn = 0.0;
    if (const char *e = std::getenv("WC_POSES_MAX_TURN")) max_turn = std::atof(e);
    auto interp = [&](double t, double &x, double &y, double &yaw) {
      auto hi = std::lower_bound(tr.begin(), tr.end(), t, [](const auto &a, double v) { return a[0] < v; });
      if (hi == tr.begin() || hi == tr.end()) return false;
      auto lo = hi - 1;
      if ((*hi)[0] - (*lo)[0] > 0.1) return false;
      const double u = (t - (*lo)[0]) / std::max(1e-9, (*hi)[0] - (*lo)[0]);
      x = (*lo)[1] + u * ((*hi)[1] - (*lo)[1]);
      y = (*lo)[2] + u * ((*hi)[2] - (*lo)[2]);
      yaw = (*lo)[3] + u * ((*hi)[3] - (*lo)[3]);
      return true;
    };
    int n_set = 0, n_nopose = 0, n_fast = 0;
    for (auto it = optimizedPoses.lower_bound(1); it != optimizedPoses.end();) {
      auto nit = nodes.find(it->first);
      double x, y, yaw, xa, ya, yawa, xb, yb, yawb;
      if (nit == nodes.end() || !interp(nit->second.getStamp(), x, y, yaw)) { it = optimizedPoses.erase(it); ++n_nopose; continue; }
      if (max_turn > 0.0 && interp(nit->second.getStamp() - 0.1, xa, ya, yawa) && interp(nit->second.getStamp() + 0.1, xb, yb, yawb) &&
          std::abs(yawb - yawa) / 0.2 * 180.0 / M_PI > max_turn) { it = optimizedPoses.erase(it); ++n_fast; continue; }
      it->second = rtabmap::Transform((float)x, (float)y, 0.0f, 0.0f, 0.0f, (float)std::atan2(std::sin(yaw), std::cos(yaw)));
      ++n_set; ++it;
    }
    printf("[poses] OVERRIDE from %s: %d nodes set, %d dropped (no pose within 0.1 s), %d dropped (turning > %.0f deg/s)\n",
           pcsv, n_set, n_nopose, n_fast, max_turn);
    add_metric("poses: OVERRIDDEN from %s (WC_POSES_CSV): %d nodes set, %d dropped without a pose, %d dropped turning > %.0f deg/s (WC_POSES_MAX_TURN)",
               pcsv, n_set, n_nopose, n_fast, max_turn);
    report_wall_thickness("pose override", optimizedPoses);
  }

  // Map origin (env WC_MAP_ORIGIN): first_node (default) re-expresses the
  // final poses so the first graph node is (0, 0) facing 0° — where
  // RTAB-Map was started and /ground_truth/initial_pose was saved, so
  // T_gt<-map = initial_pose (heading-corrected) with no extra term, and the
  // exported map, ground truth and live localization in this map compare
  // directly.  odom keeps RTAB-Map's map frame (origin = where odometry
  // started, before any driving prior to the first node).  Everything after
  // this point (scans, grid, tag overlay) uses the shifted poses; the final
  // poses are dumped to poses_final.csv in the grid's frame.  The per-stage
  // poses_*.csv above stay in RTAB-Map's frame.
  {
    const char *mo_env = std::getenv("WC_MAP_ORIGIN");
    const bool first_node_origin = !(mo_env && std::string(mo_env) == "odom");
    auto first = optimizedPoses.lower_bound(1);
    if (first_node_origin && first != optimizedPoses.end()) {
      const rtabmap::Transform F = first->second;   // copy: the loop below overwrites first->second
      const rtabmap::Transform A = rtabmap::Transform(F.x(), F.y(), F.theta()).inverse();
      for (auto &kv : optimizedPoses) kv.second = A * kv.second;
      for (auto &kv : tag_poses) kv.second = A * kv.second;
      add_metric("map origin: first node %d (was x %.3f y %.3f yaw %.2f deg in RTAB-Map's map frame; WC_MAP_ORIGIN=odom keeps that frame)",
                 first->first, F.x(), F.y(), F.theta() * 180.0 / M_PI);
    } else {
      add_metric("map origin: RTAB-Map map frame (odometry start; WC_MAP_ORIGIN=odom)");
    }
    std::ofstream pf(output_path_ + "/poses_final.csv");
    pf << "id,stamp,x,y,z,qx,qy,qz,qw\n";
    for (const auto &[nid, T] : optimizedPoses) {
      if (nid <= 0) continue;
      auto nit = nodes.find(nid);
      const Eigen::Quaternionf q = T.getQuaternionf();
      pf << nid << ',' << std::setprecision(17) << (nit != nodes.end() ? nit->second.getStamp() : 0.0)
         << std::setprecision(9) << ',' << T.x() << ',' << T.y() << ',' << T.z() << ','
         << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << '\n';
    }
    // Floor-tag (AprilTag landmark) positions in the same frame (2026-11-18): tags don't move between
    // recordings of a home, so they line recordings up for merging (pipelines/merge.py).
    std::ofstream tf(output_path_ + "/tags_final.csv");
    tf << "tag,x,y,z,yaw\n";
    for (const auto &[nid, T] : tag_poses)
      if (nid < 0)
        tf << -nid << ',' << std::setprecision(9) << T.x() << ',' << T.y() << ',' << T.z() << ',' << T.theta() << '\n';
  }

  // Snapshot final poses and tag observations for the grid overlay.
  viz_poses_ = optimizedPoses;

  tag_obs_.clear();
  for (const auto &kv : raw_landmark_links) {
    const rtabmap::Link &lk = kv.second;
    auto it = optimizedPoses.find(lk.from());
    if (it == optimizedPoses.end()) continue;
    rtabmap::Transform wt = it->second * lk.transform();
    tag_obs_[std::abs(lk.to())].push_back({wt.x(), wt.y(), wt.z()});
  }

  return true;
}

// ---------------------------------------------------------------------------
// clean_scans
// ---------------------------------------------------------------------------
// Cleans each node's depth-projected scan in base_link (x-forward, z up from
// floor; the scan's localTransform is rotation-only) into per_scan_base_.
//   1. Crop z to [kZlo, kZhi] and XY range to [kRangeMin, kRangeMax].
//      Stereo depth σ grows ~r² (≈0.4 cm @1 m, ≈1.7 cm @2.5 m on 09-29-2.db).
//   2. 2D radius outlier removal on the XY-collapsed cloud.  The grid only
//      uses XY, and real walls/obstacles stack many heights onto one line, so
//      they are dense in 2D even at grazing angles where a 3D radius filter
//      strips them.  Flying pixels at depth edges and stereo speckle stay
//      sparse in 2D and get removed (~1–8% of points per scan).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Semantic labels (semantic/label_scans.py)
// ---------------------------------------------------------------------------
// labels.bin: "WCSEM1", uint32 n_nodes, then per node int32 id, uint32 n,
// uint8 group[n] — one group per raw DB scan point (non-finite rows included),
// groups as SemGroup / label_scans.GROUPS.  Env WC_SEMANTIC: unset =
// output/<db stem>/semantic/labels.bin if it exists, 0 = off, else a path.
static const char *kSemNames[] = {"unlabelled", "structure", "door", "glass", "floor",
                                  "ceiling", "furniture", "dynamic", "other"};

bool WCDatabaseExporterDev::load_semantic_labels()
{
  if (semantic_tried_) return semantic_;
  semantic_tried_ = true;
  std::string path;
  const char *e = std::getenv("WC_SEMANTIC");
  if (e && std::string(e) == "0") {
    add_metric("semantic labels: off (WC_SEMANTIC=0)");
    return false;
  }
  if (e && *e) {
    path = e;
  } else {
    std::string stem = rtabmap_database_path_;
    const size_t sl = stem.rfind('/');
    if (sl != std::string::npos) stem = stem.substr(sl + 1);
    if (stem.size() > 3 && stem.compare(stem.size() - 3, 3, ".db") == 0) stem.resize(stem.size() - 3);
    path = std::string(PROJECT_PATH) + "/output/" + stem + "/semantic/labels.bin";
  }
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    printf("[sem] no labels at %s (run semantic/label_scans.py, or set WC_SEMANTIC)\n", path.c_str());
    add_metric("semantic labels: none (%s not found)", path.c_str());
    return false;
  }
  char magic[6];
  uint32_t n_nodes = 0;
  f.read(magic, 6);
  f.read(reinterpret_cast<char *>(&n_nodes), 4);
  if (!f || std::memcmp(magic, "WCSEM1", 6) != 0) {
    printf("[sem] %s: bad header\n", path.c_str());
    add_metric("semantic labels: unreadable %s", path.c_str());
    return false;
  }
  size_t n_pts = 0;
  std::array<size_t, kSemCount> hist{};
  for (uint32_t k = 0; k < n_nodes; ++k) {
    int32_t id = 0;
    uint32_t n = 0;
    f.read(reinterpret_cast<char *>(&id), 4);
    f.read(reinterpret_cast<char *>(&n), 4);
    std::vector<uint8_t> g(n);
    f.read(reinterpret_cast<char *>(g.data()), n);
    if (!f) {
      printf("[sem] %s: truncated at node %u\n", path.c_str(), k);
      sem_raw_.clear();
      add_metric("semantic labels: truncated %s", path.c_str());
      return false;
    }
    for (auto &v : g) { if (v >= kSemCount) v = kSemUnlabelled; ++hist[v]; }
    n_pts += n;
    sem_raw_[id] = std::move(g);
  }
  semantic_ = true;
  std::string share;
  for (int g = 1; g < kSemCount; ++g) {
    char b[64];
    std::snprintf(b, sizeof b, "%s%s %.1f%%", share.empty() ? "" : ", ", kSemNames[g],
                  100.0 * hist[g] / std::max<size_t>(1, n_pts - hist[0]));
    share += b;
  }
  printf("[sem] %u nodes, %zu points, %.1f%% labelled (%s) from %s\n", n_nodes, n_pts,
         100.0 * (n_pts - hist[0]) / std::max<size_t>(1, n_pts), share.c_str(), path.c_str());
  add_metric("semantic labels: %s  %u nodes, raw points %.1f%% labelled; of labelled: %s",
             path.c_str(), n_nodes, 100.0 * (n_pts - hist[0]) / std::max<size_t>(1, n_pts), share.c_str());
  return true;
}

// Unlabelled points (outside both camera views, or no depth agreement) take
// the majority group of their kVox world voxel, voted by the own labels of
// all scans placed with `poses`, when it has >= kMinVotes and >= kMinShare.
// Dynamic labels are not spread (people move).
void WCDatabaseExporterDev::propagate_semantic_labels(const std::map<int, rtabmap::Transform> &poses,
                                                      const char *stage)
{
  if (!semantic_) return;
  constexpr float  kVox      = 0.05f;
  constexpr int    kMinVotes = 3;
  constexpr double kMinShare = 0.6;
  auto key = [&](const Eigen::Vector3f &w) {
    const int64_t x = (int64_t)std::floor(w.x() / kVox) + (1 << 20);
    const int64_t y = (int64_t)std::floor(w.y() / kVox) + (1 << 20);
    const int64_t z = (int64_t)std::floor(w.z() / kVox) + (1 << 20);
    return (uint64_t)((x << 42) | (y << 21) | z);
  };
  std::unordered_map<uint64_t, std::array<uint16_t, kSemCount>> votes;
  votes.reserve(1 << 21);
  for (const auto &[nid, own] : per_scan_sem_own_) {
    auto pit = poses.find(nid);
    auto bit = per_scan_base_.find(nid);
    if (pit == poses.end() || bit == per_scan_base_.end()) continue;
    const Eigen::Affine3f T = pit->second.toEigen3f();
    const auto &pts = bit->second;
    for (size_t k = 0; k < pts.size(); ++k) {
      const uint8_t g = own[k];
      if (g == kSemUnlabelled || g == kSemDynamic) continue;
      auto &v = votes[key(T * Eigen::Vector3f(pts[k].x, pts[k].y, pts[k].z))];
      if (v[g] < 65535) ++v[g];
    }
  }
  size_t n_all = 0, n_own = 0, n_prop = 0;
  per_scan_sem_.clear();
  for (const auto &[nid, own] : per_scan_sem_own_) {
    auto &out = per_scan_sem_[nid];
    out = own;
    auto pit = poses.find(nid);
    auto bit = per_scan_base_.find(nid);
    n_all += own.size();
    if (pit == poses.end() || bit == per_scan_base_.end()) continue;
    const Eigen::Affine3f T = pit->second.toEigen3f();
    const auto &pts = bit->second;
    for (size_t k = 0; k < pts.size(); ++k) {
      if (own[k] != kSemUnlabelled) { ++n_own; continue; }
      auto vit = votes.find(key(T * Eigen::Vector3f(pts[k].x, pts[k].y, pts[k].z)));
      if (vit == votes.end()) continue;
      int best = 0, tot = 0;
      for (int g = 1; g < kSemCount; ++g) { tot += vit->second[g]; if (vit->second[g] > vit->second[best]) best = g; }
      if (best == 0 || tot < kMinVotes || vit->second[best] < kMinShare * tot) continue;
      out[k] = (uint8_t)best;
      ++n_prop;
    }
  }
  printf("[sem] %s: %zu cleaned points, own label %.1f%%, +%.1f%% from %.0f cm voxels (%zu voxels)\n", stage, n_all,
         100.0 * n_own / std::max<size_t>(1, n_all), 100.0 * n_prop / std::max<size_t>(1, n_all), kVox * 100, votes.size());
  add_metric("semantic propagation (%s): cleaned points %zu, own label %.1f%%, voxel majority +%.1f%% (%.0f cm, >= %d votes, >= %.0f%% share)",
             stage, n_all, 100.0 * n_own / std::max<size_t>(1, n_all), 100.0 * n_prop / std::max<size_t>(1, n_all),
             kVox * 100, kMinVotes, kMinShare * 100);
}

void WCDatabaseExporterDev::clean_scans()
{
  load_semantic_labels();
  // Dynamic (person/animal) points are dropped after the outlier filter, so
  // they don't reach ICP, Manhattan or the grid.  Env WC_SEM_DYNAMIC=0 keeps them.
  bool sem_drop_dynamic = true;
  if (const char *e = std::getenv("WC_SEM_DYNAMIC")) sem_drop_dynamic = std::atoi(e) != 0;
  size_t n_sem_nodes = 0, n_sem_mismatch = 0, n_sem_dynamic = 0;
  per_scan_sem_own_.clear();
  per_scan_sem_.clear();

  constexpr float kZlo          = 0.05f, kZhi = 2.00f;
  constexpr float kRangeMin     = 0.30f;  // wheelchair body / user's legs
  // depth noise ~r²; scans are capped at 2.5 m anyway.  Env WC_SCAN_RANGE_MAX
  // (m) lowers it, e.g. for a reference map from well-covered recordings.
  float kRangeMax = 2.50f;
  if (const char *e = std::getenv("WC_SCAN_RANGE_MAX")) kRangeMax = std::min(2.5f, (float)std::atof(e));
  constexpr float kRorRadius    = 0.05f;  // 2D neighbour search radius (m)
  constexpr int   kRorMinNeigh  = 12;     // neighbours required (excluding self)
  constexpr int   kMinScanPts   = 50;     // drop scans left nearly empty after cleaning

  per_scan_base_.clear();
  scan_local_tf_.clear();

  // Scan scale correction (env WC_SCAN_XSCALE / WC_SCAN_YSCALE, default 1 = off).
  // EXPERIMENTAL — NOT RECOMMENDED.  Single-scan corner angles on 10-08-01
  // vary as -1.8°·sin(2α) (α = corner orientation in the scan), which looked
  // like a ~3.3% sideways-vs-forward scale error, and y *= 1/1.033 removes that
  // pattern.  But it makes multi-scan wall consistency WORSE (global wall
  // spread with GT poses 30.9 -> 34.3 mm at y 0.968), so the scale hypothesis
  // is rejected; the cause of the corner pattern is still open.  Kept only for
  // experiments.  Applied to x/y in base_link before cropping.
  float scan_xscale = 1.0f, scan_yscale = 1.0f;
  if (const char *e = std::getenv("WC_SCAN_XSCALE")) scan_xscale = (float)std::atof(e);
  if (const char *e = std::getenv("WC_SCAN_YSCALE")) scan_yscale = (float)std::atof(e);
  if (scan_xscale != 1.0f || scan_yscale != 1.0f)
    printf("[scan] scale correction x %.4f  y %.4f\n", scan_xscale, scan_yscale);
  const double cam_yaw = camera_yaw_rad();   // DEV: rotate scans with the tag detections
  double cam_dx = 0.0, cam_dy = 0.0;
  const bool cam_off = camera_offset_m(cam_dx, cam_dy);   // DEV: shift scans with the tag detections

  // Top-of-view edge filter.  Points along the top border of the depth image
  // are unreliable; seen from a similar spot on several passes they repeat and
  // survive every persistence test (10-08-01: a false object in I3, all 37 hits
  // within 9.3 cm of the top edge at 2.2 m).  The edge is measured from this
  // recording (99.5th-pct height per 10 cm of range, every 4th scan), and
  // points within kTopEdgeMargin of it beyond kTopEdgeMinR are dropped.
  // Cost on the user's marked features: 0–7% of their hits.
  constexpr bool  kTopEdgeFilter = true;
  constexpr float kTopEdgeMargin = 0.10f;  // m below the edge
  constexpr float kTopEdgeMinR   = 1.8f;   // m; nearer the edge is inside the band anyway
  constexpr float kEdgeRBin = 0.10f, kEdgeZBin = 0.01f, kEdgeZ0 = -0.5f;
  constexpr int   kEdgeNR = 27, kEdgeNZ = 300;
  std::vector<float> top_edge(kEdgeNR, 1e9f);   // z of the top edge per range bin (1e9 = unknown → no filtering)
  if (kTopEdgeFilter) {
    std::vector<std::vector<uint32_t>> hist(kEdgeNR, std::vector<uint32_t>(kEdgeNZ, 0));
    int k = 0;
    for (auto iter = optimizedPoses.lower_bound(1); iter != optimizedPoses.end(); ++iter) {
      if (k++ % 4) continue;
      auto node_it = nodes.find(iter->first);
      if (node_it == nodes.end()) continue;
      rtabmap::LaserScan scan;
      node_it->second.sensorData().uncompressData(nullptr, nullptr, &scan);
      if (scan.isEmpty()) continue;
      auto pts = rtabmap::util3d::laserScanToPointCloud(scan, scan.localTransform());
      for (const auto &pt : pts->points) {
        if (!pcl::isFinite(pt)) continue;
        const float r = std::hypot(pt.x * scan_xscale, pt.y * scan_yscale);
        const int rb = (int)(r / kEdgeRBin), zb = (int)((pt.z - kEdgeZ0) / kEdgeZBin);
        if (rb < 0 || rb >= kEdgeNR || zb < 0 || zb >= kEdgeNZ) continue;
        ++hist[rb][zb];
      }
    }
    for (int rb = 0; rb < kEdgeNR; ++rb) {
      uint64_t tot = 0;
      for (uint32_t c : hist[rb]) tot += c;
      if (tot < 100) continue;
      uint64_t acc = 0;
      for (int zb = 0; zb < kEdgeNZ; ++zb) {
        acc += hist[rb][zb];
        if (acc >= 0.995 * tot) { top_edge[rb] = kEdgeZ0 + (zb + 1) * kEdgeZBin; break; }
      }
    }
  }
  auto near_top_edge = [&](float r, float z) {
    if (!kTopEdgeFilter || r <= kTopEdgeMinR) return false;
    const int rb = std::min(kEdgeNR - 1, (int)(r / kEdgeRBin));
    return top_edge[rb] < 1e8f && z > top_edge[rb] - kTopEdgeMargin;
  };
  size_t n_top_edge = 0;

  int n_scans = 0, n_dropped = 0;
  size_t n_raw = 0, n_cropped = 0, n_kept = 0;
  for (auto iter = optimizedPoses.lower_bound(1); iter != optimizedPoses.end(); ++iter) {
    auto node_it = nodes.find(iter->first);
    if (node_it == nodes.end()) continue;

    rtabmap::LaserScan scan;
    node_it->second.sensorData().uncompressData(nullptr, nullptr, &scan);
    if (scan.isEmpty()) continue;

    auto base_pts = rtabmap::util3d::laserScanToPointCloud(scan, scan.localTransform());
    if (scan_xscale != 1.0f || scan_yscale != 1.0f)
      for (auto &pt : base_pts->points) { pt.x *= scan_xscale; pt.y *= scan_yscale; }
    if (cam_yaw != 0.0) {                       // DEV: camera yaw correction (about base_link)
      const float c = (float)std::cos(cam_yaw), sn = (float)std::sin(cam_yaw);
      for (auto &pt : base_pts->points) { const float x = pt.x; pt.x = c * x - sn * pt.y; pt.y = sn * x + c * pt.y; }
    }
    if (cam_off) {                              // DEV: camera translation correction (base_link)
      for (auto &pt : base_pts->points) { pt.x += (float)cam_dx; pt.y += (float)cam_dy; }
    }
    n_raw += base_pts->size();

    // Semantic label of each base_pts point.  labels.bin follows the raw DB
    // scan rows; laserScanToPointCloud drops non-finite rows of unorganized
    // scans, so map through the finite rows when the counts differ.
    std::vector<uint8_t> pt_sem;
    if (semantic_) {
      auto sit = sem_raw_.find(iter->first);
      if (sit != sem_raw_.end()) {
        const auto &raw = sit->second;
        if (raw.size() == base_pts->size()) {
          pt_sem = raw;
        } else if ((int)raw.size() == scan.size()) {
          pt_sem.reserve(base_pts->size());
          for (int i = 0; i < scan.size(); ++i)
            if (pcl::isFinite(rtabmap::util3d::laserScanToPoint(scan, i))) pt_sem.push_back(raw[i]);
          if (pt_sem.size() != base_pts->size()) pt_sem.clear();
        }
        if (pt_sem.empty()) ++n_sem_mismatch; else ++n_sem_nodes;
      }
    }

    // 1. Crop.  flat is the same cloud with z=0 for the 2D outlier filter.
    pcl::PointCloud<pcl::PointXYZ>::Ptr cropped(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr flat(new pcl::PointCloud<pcl::PointXYZ>);
    std::vector<uint8_t> crop_sem;
    cropped->reserve(base_pts->size());
    flat->reserve(base_pts->size());
    for (size_t pi = 0; pi < base_pts->size(); ++pi) {
      const auto &pt = base_pts->points[pi];
      if (!pcl::isFinite(pt)) continue;
      if (pt.z < kZlo || pt.z > kZhi) continue;
      float r = std::hypot(pt.x, pt.y);
      if (r < kRangeMin || r > kRangeMax) continue;
      if (near_top_edge(r, pt.z)) { ++n_top_edge; continue; }
      cropped->push_back(pt);
      flat->push_back(pcl::PointXYZ(pt.x, pt.y, 0.0f));
      if (semantic_) crop_sem.push_back(pt_sem.empty() ? (uint8_t)kSemUnlabelled : pt_sem[pi]);
    }
    n_cropped += cropped->size();

    // 2. 2D radius outlier removal.
    pcl::Indices kept;
    if (!flat->empty()) {
      pcl::RadiusOutlierRemoval<pcl::PointXYZ> ror;
      ror.setInputCloud(flat);
      ror.setRadiusSearch(kRorRadius);
      ror.setMinNeighborsInRadius(kRorMinNeigh);
      ror.filter(kept);
    }
    if ((int)kept.size() < kMinScanPts) { ++n_dropped; continue; }
    n_kept += kept.size();

    scan_local_tf_[iter->first] = scan.localTransform();
    auto &pts = per_scan_base_[iter->first];
    pts.reserve(kept.size());
    std::vector<uint8_t> *sem = semantic_ ? &per_scan_sem_own_[iter->first] : nullptr;
    if (sem) sem->reserve(kept.size());
    for (auto idx : kept) {
      if (sem && sem_drop_dynamic && crop_sem[idx] == kSemDynamic) { ++n_sem_dynamic; continue; }
      const auto &p = cropped->points[idx];
      pts.emplace_back(p.x, p.y, p.z);
      if (sem) sem->push_back(crop_sem[idx]);
    }
    ++n_scans;
  }
  if (semantic_) {
    per_scan_sem_ = per_scan_sem_own_;
    printf("[sem] labels on %zu scans (%zu nodes with a point-count mismatch -> unlabelled); %zu dynamic points dropped\n",
           n_sem_nodes, n_sem_mismatch, n_sem_dynamic);
    add_metric("semantic scans: %zu labelled, %zu count mismatches; dynamic points %s: %zu (WC_SEM_DYNAMIC)",
               n_sem_nodes, n_sem_mismatch, sem_drop_dynamic ? "dropped" : "kept", n_sem_dynamic);
  }
  printf("[scan] %d scans cleaned (%d dropped < %d pts)\n", n_scans, n_dropped, kMinScanPts);
  add_metric("scan clean: scans=%d dropped=%d  pts raw=%zu crop=%zu kept=%zu  ROR removed %.1f%% (r=%.2f k=%d)",
             n_scans, n_dropped, n_raw, n_cropped, n_kept,
             n_cropped ? 100.0 * (n_cropped - n_kept) / n_cropped : 0.0,
             kRorRadius, kRorMinNeigh);
  add_metric("scan scale: x %.4f  y %.4f  (WC_SCAN_XSCALE / WC_SCAN_YSCALE)", scan_xscale, scan_yscale);
  {
    const int rb18 = (int)(1.85f / kEdgeRBin), rb22 = (int)(2.25f / kEdgeRBin);
    add_metric("scan top-edge filter: %s  dropped %zu points (%.2f%% of cropped) within %.2f m of the top of view beyond %.1f m  (edge z @1.85 m %.2f, @2.25 m %.2f)",
               kTopEdgeFilter ? "on" : "off", n_top_edge,
               n_cropped + n_top_edge ? 100.0 * n_top_edge / (n_cropped + n_top_edge) : 0.0,
               kTopEdgeMargin, kTopEdgeMinR, top_edge[rb18] < 1e8f ? top_edge[rb18] : 0.0f, top_edge[rb22] < 1e8f ? top_edge[rb22] : 0.0f);
  }
  printf("[scan] points: raw=%zu  after crop=%zu  after 2D ROR(r=%.2f,k=%d)=%zu  (%.1f%% removed by ROR)\n",
         n_raw, n_cropped, kRorRadius, kRorMinNeigh, n_kept,
         n_cropped ? 100.0 * (n_cropped - n_kept) / n_cropped : 0.0);
}

// ---------------------------------------------------------------------------
// refine_poses_with_local_map_icp
// ---------------------------------------------------------------------------
// The tag graph fixes the global shape, but tag pose noise (a few cm / deg at
// 1–2 m) jitters neighbouring poses and smears walls.  This adds scan-matching
// constraints between spatially close, path-distant nodes:
//
//   1. Query a node every kQueryStep m / kQueryYaw rad of travel.
//   2. Submap = cleaned scans of nodes within kSubmapRadius (XY) whose path
//      distance to the query is ≥ kMinPathSep (so it is a different view, not
//      the same frames), in the query node's current frame.  Merging several
//      nodes widens the narrow (~87°, ≤2.5 m) depth FOV — scan-to-scan ICP is
//      degenerate on it (29% of scans on 09-29-2.db are ~one straight wall).
//   3. Point-to-plane ICP, identity guess, 3DoF when Reg/Force3DoF.  Low
//      structural complexity (single wall) → rejected, not half-constrained.
//   4. Accepted (overlap ≥ kMinOverlap) → kLocalSpaceClosure link from the
//      nearest submap node to the query.  Its (x, y, yaw) information comes
//      from the matched wall normals, so directions the scan cannot see
//      (along a single wall) carry ~no weight; RTABMap's ICP covariance is
//      isotropic and made those links fight the tags.
//   5. Re-optimize tag graph + ICP links with Optimizer/Robust (Vertigo
//      switchable constraints) so bad registrations get switched off instead
//      of dragging poses.
// Repeated kRounds times; each round rebuilds the ICP links from the updated
// poses (the tag graph in `links` is the fixed base).
// ---------------------------------------------------------------------------
void WCDatabaseExporterDev::refine_poses_with_local_map_icp(
    const rtabmap::ParametersMap &parameters,
    std::map<int, rtabmap::Transform> &tag_poses)
{
  // Off by default (it wasn't helping); env WC_LMICP_ROUNDS=N turns it on.
  // Env WC_LMICP_DUMP=<csv> writes one row per query (status, overlap, the
  // correction T in the query frame, the query pose) for offline checks
  // against ground truth.
  int kRounds = 0;
  if (const char *e = std::getenv("WC_LMICP_ROUNDS")) kRounds = std::max(0, std::atoi(e));
  FILE *icp_dump = nullptr;
  if (const char *e = std::getenv("WC_LMICP_DUMP")) {
    icp_dump = std::fopen(e, "w");
    if (icp_dump) std::fprintf(icp_dump, "round,qid,status,n_submap,overlap,tx,ty,tyaw,qx,qy,qyaw,strong_dir,weak_ratio\n");
  }
  constexpr float  kQueryStep      = 0.25f;   // m of travel between query nodes
  constexpr float  kQueryYaw       = 0.26f;   // rad (~15°) of turn between query nodes
  constexpr int    kMinQueryPts    = 500;     // skip near-empty query scans
  constexpr float  kSubmapRadius   = 2.0f;    // m, XY distance to candidate nodes
  constexpr float  kMinPathSep     = 1.0f;    // m of path between query and submap nodes
  constexpr int    kMinSubmapNodes = 3;
  constexpr int    kMaxSubmapNodes = 30;
  constexpr float  kVoxel          = 0.04f;   // ICP voxel for both clouds (m); 0.02 gave the same walls at 3× the time
  constexpr int    kNormalK        = 10;      // ICP point-to-plane normal neighbours (use 20 at 2 cm voxel)
  constexpr float  kOverlapDist    = 0.10f;   // m, query→submap NN distance counted as overlap
  constexpr float  kMinOverlap     = 0.30f;   // fraction of voxelized query points overlapping
  constexpr float  kNormalRadius   = 0.10f;   // m, submap neighbourhood for 2D wall normals
  constexpr double kVarLinMin      = 0.0004;  // (2 cm)² variance of the best-constrained xy direction
  constexpr double kVarAngMin      = 0.0003;  // (~1°)² floor on yaw variance

  if (per_scan_base_.empty()) {
    printf("[lmicp] No cleaned scans — skipping local-map ICP\n");
    return;
  }

  auto f3 = parameters.find(rtabmap::Parameters::kRegForce3DoF());
  std::string force3dof = f3 != parameters.end() ? f3->second : "true";

  // Voxelization and the overlap check are done here rather than inside
  // RegistrationIcp: its correspondence count is backend-dependent (with
  // libpointmatcher it rejected 68% of queries on 09-29-2.db whose measured
  // overlap was fine), so we measure overlap ourselves after registration.
  rtabmap::ParametersMap icp_params;
  icp_params[rtabmap::Parameters::kRegForce3DoF()]                        = force3dof;
  icp_params[rtabmap::Parameters::kIcpVoxelSize()]                        = "0";
  icp_params[rtabmap::Parameters::kIcpPointToPlane()]                     = "true";
  icp_params[rtabmap::Parameters::kIcpPointToPlaneK()]                    = std::to_string(kNormalK);
  icp_params[rtabmap::Parameters::kIcpPointToPlaneRadius()]               = "0";
  icp_params[rtabmap::Parameters::kIcpPointToPlaneMinComplexity()]        = "0.02";
  icp_params[rtabmap::Parameters::kIcpPointToPlaneLowComplexityStrategy()] = "0";  // reject
  icp_params[rtabmap::Parameters::kIcpMaxCorrespondenceDistance()]        = "0.10";
  icp_params[rtabmap::Parameters::kIcpReciprocalCorrespondences()]        = "false"; // dense submap vs sparse scan
  icp_params[rtabmap::Parameters::kIcpCorrespondenceRatio()]              = "0";     // checked below
  icp_params[rtabmap::Parameters::kIcpIterations()]                       = "30";
  icp_params[rtabmap::Parameters::kIcpMaxTranslation()]                   = "0.20";
  icp_params[rtabmap::Parameters::kIcpMaxRotation()]                      = "0.10";
  rtabmap::RegistrationIcp icp(icp_params);

  auto voxelize = [&](const pcl::PointCloud<pcl::PointXYZ>::Ptr &cloud) {
    pcl::PointCloud<pcl::PointXYZ>::Ptr out(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::VoxelGrid<pcl::PointXYZ> vg;
    vg.setInputCloud(cloud);
    vg.setLeafSize(kVoxel, kVoxel, kVoxel);
    vg.filter(*out);
    return out;
  };
  auto to_sensor_data = [](const pcl::PointCloud<pcl::PointXYZ> &cloud) {
    cv::Mat m(1, (int)cloud.size(), CV_32FC3);
    float *p = m.ptr<float>();
    for (const auto &pt : cloud.points) { *p++ = pt.x; *p++ = pt.y; *p++ = pt.z; }
    rtabmap::SensorData d;
    d.setLaserScan(rtabmap::LaserScan(m, (int)cloud.size(), 0.0f, rtabmap::LaserScan::kXYZ));
    return d;
  };

  printf("\n[lmicp] ── Local-map ICP (%d rounds, force3DoF=%s) ──────────────\n",
         kRounds, force3dof.c_str());
  add_metric("lmicp config: rounds=%d step=%.2fm/%.2frad submap r=%.1fm sep=%.1fm nodes=%d-%d voxel=%.2f normalK=%d corr>=%.2f var_min=%.4f/%.4f",
             kRounds, kQueryStep, kQueryYaw, kSubmapRadius, kMinPathSep,
             kMinSubmapNodes, kMaxSubmapNodes, kVoxel, kNormalK, kMinOverlap, kVarLinMin, kVarAngMin);

  const std::multimap<int, rtabmap::Link> tag_graph = links;  // as left by the tag GTSAM passes

  report_wall_thickness("rtabmap graph", rtabmap_graph_poses_);
  report_wall_thickness("tag GTSAM   ", optimizedPoses);

  for (int round = 1; round <= kRounds; ++round) {
    UTimer timer;

    // Path distance along node-ID order (≈ time).
    std::map<int, float> cum;
    {
      float d = 0.0f;
      const rtabmap::Transform *prev = nullptr;
      for (auto it = optimizedPoses.lower_bound(1); it != optimizedPoses.end(); ++it) {
        if (prev) d += std::hypot(it->second.x() - prev->x(), it->second.y() - prev->y());
        cum[it->first] = d;
        prev = &it->second;
      }
    }

    // Submap candidates: every node with a cleaned scan.
    struct Cand { int id; float x, y; };
    std::vector<Cand> cands;
    for (const auto &[nid, pts] : per_scan_base_) {
      auto pit = optimizedPoses.find(nid);
      if (pit == optimizedPoses.end()) continue;
      cands.push_back({nid, pit->second.x(), pit->second.y()});
    }

    // Query nodes: one per kQueryStep of travel or kQueryYaw of turn.
    std::vector<int> queries;
    {
      const rtabmap::Transform *last = nullptr;
      for (const auto &c : cands) {
        if ((int)per_scan_base_.at(c.id).size() < kMinQueryPts) continue;
        const rtabmap::Transform &p = optimizedPoses.at(c.id);
        if (last) {
          rtabmap::Transform d = last->inverse() * p;
          if (std::hypot(d.x(), d.y()) < kQueryStep && std::abs(d.theta()) < kQueryYaw) continue;
        }
        queries.push_back(c.id);
        last = &p;
      }
    }
    printf("[lmicp] round %d: %zu query nodes, %zu candidate scans\n",
           round, queries.size(), cands.size());
    fflush(stdout);

    std::multimap<int, rtabmap::Link> icp_links;
    std::map<std::string, int> reject_reasons;
    int n_no_submap = 0, n_low_corr = 0, n_ok = 0;
    double sum_dt = 0.0, sum_dyaw = 0.0, sum_strong = 0.0, sum_weak = 0.0;
    std::vector<float> overlaps;  // every converged registration, accepted or not
    std::vector<double> constraint_ratios;  // sqrt(λweak/λstrong) of accepted links

    for (size_t qi = 0; qi < queries.size(); ++qi) {
      if (qi > 0 && qi % 100 == 0) {
        printf("[lmicp]   %zu / %zu  (ok=%d no_submap=%d rejected=%zu)\n",
               qi, queries.size(), n_ok, n_no_submap, qi - n_ok - n_no_submap);
        fflush(stdout);
      }
      const int qid = queries[qi];
      const rtabmap::Transform &Pq = optimizedPoses.at(qid);
      const float qc = cum.at(qid);
      int n_sub = 0;
      auto dump = [&](const char *status, float overlap, const rtabmap::Transform &T, double strong_dir, double ratio) {
        if (!icp_dump) return;
        std::fprintf(icp_dump, "%d,%d,%s,%d,%.3f,%.4f,%.4f,%.5f,%.4f,%.4f,%.5f,%.4f,%.3f\n", round, qid, status, n_sub, overlap,
                     T.isNull() ? 0.0f : T.x(), T.isNull() ? 0.0f : T.y(), T.isNull() ? 0.0f : T.theta(),
                     Pq.x(), Pq.y(), Pq.theta(), strong_dir, ratio);
      };

      std::vector<std::pair<float, int>> near;  // (XY distance, node id)
      for (const auto &c : cands) {
        if (std::abs(cum.at(c.id) - qc) < kMinPathSep) continue;
        float d = std::hypot(c.x - Pq.x(), c.y - Pq.y());
        if (d <= kSubmapRadius) near.push_back({d, c.id});
      }
      n_sub = (int)near.size();
      if ((int)near.size() < kMinSubmapNodes) { ++n_no_submap; dump("no_submap", 0, rtabmap::Transform(), 0, 0); continue; }
      const int ref_id = std::min_element(near.begin(), near.end())->second;

      if ((int)near.size() > kMaxSubmapNodes) {
        // Even spread over node ID so every pass through this area
        // contributes, rather than the nearest cluster from a single pass.
        std::sort(near.begin(), near.end(),
                  [](const auto &a, const auto &b) { return a.second < b.second; });
        std::vector<std::pair<float, int>> picked;
        for (int k = 0; k < kMaxSubmapNodes; ++k)
          picked.push_back(near[(size_t)k * near.size() / kMaxSubmapNodes]);
        near.swap(picked);
      }

      // Submap in the query node's current frame.
      pcl::PointCloud<pcl::PointXYZ>::Ptr sub(new pcl::PointCloud<pcl::PointXYZ>);
      const rtabmap::Transform Pq_inv = Pq.inverse();
      for (const auto &[d, nid] : near) {
        Eigen::Affine3f T = (Pq_inv * optimizedPoses.at(nid)).toEigen3f();
        for (const auto &p : per_scan_base_.at(nid)) {
          Eigen::Vector3f w = T * Eigen::Vector3f(p.x, p.y, p.z);
          sub->push_back(pcl::PointXYZ(w.x(), w.y(), w.z()));
        }
      }
      pcl::PointCloud<pcl::PointXYZ>::Ptr qcloud(new pcl::PointCloud<pcl::PointXYZ>);
      for (const auto &p : per_scan_base_.at(qid)) qcloud->push_back(pcl::PointXYZ(p.x, p.y, p.z));

      auto sub_v = voxelize(sub);
      auto q_v   = voxelize(qcloud);
      const int n_q = (int)q_v->size();
      if (n_q == 0 || sub_v->empty()) { ++n_no_submap; dump("no_submap", 0, rtabmap::Transform(), 0, 0); continue; }

      // from = submap (query frame), to = query scan → T is the corrected pose
      // of the query in its own old frame: Pq' = Pq · T.
      rtabmap::RegistrationInfo info;
      rtabmap::Transform T = icp.computeTransformation(
          to_sensor_data(*sub_v), to_sensor_data(*q_v),
          rtabmap::Transform::getIdentity(), &info);
      if (T.isNull()) {
        std::string why = info.rejectedMsg.substr(0, info.rejectedMsg.find_first_of("0123456789("));
        reject_reasons[why.empty() ? "unknown" : why.substr(0, 70)]++;
        dump("icp_rejected", 0, rtabmap::Transform(), 0, 0);
        continue;
      }

      // After registration, for each query voxel:
      //  - overlap: nearest submap voxel within kOverlapDist;
      //  - constraint: the 2D normal n of the submap surface there (PCA of XY
      //    neighbours) gives one point-to-plane row J = [n_x, n_y, n × r],
      //    r = lever arm from the query origin.  H = Σ JᵀJ is the (x, y, yaw)
      //    information in the query frame — strong across walls, ~0 along a
      //    single wall, so ICP sliding along a corridor carries no weight.
      const Eigen::Affine3f Tq = T.toEigen3f();
      pcl::KdTreeFLANN<pcl::PointXYZ> kd;
      kd.setInputCloud(sub_v);
      pcl::Indices nn(1), nbr;
      std::vector<float> nd2(1), nbr_d2;
      int n_in = 0;
      Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
      for (const auto &p : q_v->points) {
        const Eigen::Vector3f w = Tq * p.getVector3fMap();
        const pcl::PointXYZ wp(w.x(), w.y(), w.z());
        if (kd.nearestKSearch(wp, 1, nn, nd2) <= 0 || nd2[0] > kOverlapDist * kOverlapDist)
          continue;
        ++n_in;

        if (kd.radiusSearch(sub_v->points[nn[0]], kNormalRadius, nbr, nbr_d2) < 5) continue;
        double mx = 0, my = 0;
        for (auto j : nbr) { mx += sub_v->points[j].x; my += sub_v->points[j].y; }
        mx /= nbr.size(); my /= nbr.size();
        double a = 0, b = 0, c = 0;
        for (auto j : nbr) {
          double dx = sub_v->points[j].x - mx, dy = sub_v->points[j].y - my;
          a += dx * dx; b += dx * dy; c += dy * dy;
        }
        const double h    = std::sqrt(0.25 * (a - c) * (a - c) + b * b);
        const double lmin = 0.5 * (a + c) - h, lmax = 0.5 * (a + c) + h;
        if (lmax <= 0.0 || lmin > 0.25 * lmax) continue;  // not line-like (corner / clutter)
        Eigen::Vector2d n = std::abs(b) > 1e-12 ? Eigen::Vector2d(b, lmin - a)
                          : (a < c ? Eigen::Vector2d(1, 0) : Eigen::Vector2d(0, 1));
        n.normalize();
        const double rx = w.x() - T.x(), ry = w.y() - T.y();
        const Eigen::Vector3d J(n.x(), n.y(), n.x() * -ry + n.y() * rx);
        H += J * J.transpose();
      }
      const float overlap = (float)n_in / n_q;
      overlaps.push_back(overlap);
      if (overlap < kMinOverlap) { ++n_low_corr; dump("low_overlap", overlap, T, 0, 0); continue; }

      // Scale so the best-constrained xy direction gets variance kVarLinMin
      // (per-point rows are correlated, so raw H is wildly overconfident);
      // weaker directions keep their ratio.  Yaw is capped at 1/kVarAngMin via
      // a symmetric D·H·D scaling so the matrix stays PSD.
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(H.topLeftCorner<2, 2>());
      const double l_weak = std::max(0.0, es.eigenvalues()(0));
      const double l_strong = es.eigenvalues()(1);
      if (l_strong <= 0.0) { ++n_low_corr; dump("low_overlap", overlap, T, 0, 0); continue; }
      dump("ok", overlap, T, std::atan2(es.eigenvectors()(1, 1), es.eigenvectors()(0, 1)), std::sqrt(l_weak / l_strong));
      Eigen::Matrix3d I3 = ((1.0 / kVarLinMin) / l_strong) * H;
      if (I3(2, 2) > 1.0 / kVarAngMin) {
        const double k = std::sqrt((1.0 / kVarAngMin) / I3(2, 2));
        I3.row(2) *= k;
        I3.col(2) *= k;
      }

      const Eigen::Vector2d t_corr(T.x(), T.y());
      sum_dt   += t_corr.norm();
      sum_dyaw += std::abs(T.theta());
      sum_strong += std::abs(t_corr.dot(es.eigenvectors().col(1)));
      sum_weak   += std::abs(t_corr.dot(es.eigenvectors().col(0)));
      constraint_ratios.push_back(std::sqrt(l_weak / l_strong));

      // Link ref → query, measured relative pose Pref⁻¹ · Pq · T.  GTSAM's
      // Pose2 between-factor error is in the "to" (query) frame, matching H.
      rtabmap::Transform rel = optimizedPoses.at(ref_id).inverse() * Pq * T;
      cv::Mat inf = cv::Mat::zeros(6, 6, CV_64FC1);
      const int idx3[3] = {0, 1, 5};  // x, y, yaw
      for (int r = 0; r < 3; ++r)
        for (int cc = 0; cc < 3; ++cc)
          inf.at<double>(idx3[r], idx3[cc]) = I3(r, cc);
      inf.at<double>(2, 2) = 1.0 / kVarLinMin;  // z, roll, pitch: unused in 2D
      inf.at<double>(3, 3) = inf.at<double>(4, 4) = 1.0 / kVarAngMin;
      icp_links.insert({ref_id,
          rtabmap::Link(ref_id, qid, rtabmap::Link::kLocalSpaceClosure, rel, inf)});
      ++n_ok;
    }

    int n_rejected = 0;
    for (const auto &[why, n] : reject_reasons) n_rejected += n;
    const double t_icp = timer.ticks();
    printf("[lmicp] round %d: %d links accepted / %zu queries  (no_submap=%d icp_rejected=%d low_overlap=%d)  %.1f s\n",
           round, n_ok, queries.size(), n_no_submap, n_rejected, n_low_corr, t_icp);
    for (const auto &[why, n] : reject_reasons)
      printf("[lmicp]   rejected %4d × %s\n", n, why.c_str());
    if (n_ok > 0)
      printf("[lmicp]   mean ICP correction: %.3f m, %.2f°\n",
             sum_dt / n_ok, sum_dyaw / n_ok * 180.0 / M_PI);
    add_metric("lmicp round %d: queries=%zu accepted=%d no_submap=%d icp_rejected=%d low_overlap=%d  mean corr %.1f mm / %.2f deg  (%.0f s)",
               round, queries.size(), n_ok, n_no_submap, n_rejected, n_low_corr,
               n_ok ? 1000.0 * sum_dt / n_ok : 0.0,
               n_ok ? sum_dyaw / n_ok * 180.0 / M_PI : 0.0, t_icp);
    if (!overlaps.empty()) {
      std::sort(overlaps.begin(), overlaps.end());
      auto pct = [&](double q) { return overlaps[(size_t)(q * (overlaps.size() - 1))]; };
      add_metric("  round %d overlap@%.2fm (converged n=%zu): p10 %.2f  p25 %.2f  median %.2f  p75 %.2f",
                 round, kOverlapDist, overlaps.size(), pct(0.10), pct(0.25), pct(0.50), pct(0.75));
    }
    if (n_ok > 0) {
      std::sort(constraint_ratios.begin(), constraint_ratios.end());
      auto cr = [&](double q) { return constraint_ratios[(size_t)(q * (constraint_ratios.size() - 1))]; };
      add_metric("  round %d correction split: strong-axis %.1f mm  weak-axis %.1f mm   constraint ratio sqrt(weak/strong): p10 %.2f  median %.2f  p90 %.2f",
                 round, 1000.0 * sum_strong / n_ok, 1000.0 * sum_weak / n_ok,
                 cr(0.10), cr(0.50), cr(0.90));
    }
    for (const auto &[why, n] : reject_reasons)
      add_metric("  round %d rejected %d x %s", round, n, why.c_str());
    if (n_ok == 0) break;

    // Re-optimize: tag graph + this round's ICP links.
    std::multimap<int, rtabmap::Link> round_links = tag_graph;
    round_links.insert(icp_links.begin(), icp_links.end());

    std::set<int> referenced;
    for (const auto &kv : round_links) {
      referenced.insert(kv.second.from());
      referenced.insert(kv.second.to());
    }
    std::map<int, rtabmap::Transform> initial;
    for (const auto &[nid, pose] : optimizedPoses)
      if (nid > 0 || referenced.count(nid)) initial[nid] = pose;
    for (const auto &[nid, pose] : tag_poses)
      if (referenced.count(nid)) initial[nid] = pose;

    rtabmap::ParametersMap opt_params = parameters;
    opt_params[rtabmap::Parameters::kOptimizerRobust()] = "true";
    rtabmap::Optimizer *opt = rtabmap::Optimizer::create(opt_params);
    cv::Mat out_cov;
    std::map<int, rtabmap::Transform> new_poses =
        opt->optimize(initial.lower_bound(1)->first, initial, round_links, out_cov);
    delete opt;

    if (new_poses.empty()) {
      std::cerr << "[lmicp] round " << round << " optimization failed, keeping previous poses\n";
      add_metric("lmicp round %d re-opt: FAILED (kept previous poses)", round);
      break;
    }

    double sum_t = 0.0, sum_r = 0.0, max_t = 0.0;
    int n_moved = 0;
    for (const auto &[nid, pose] : new_poses) {
      if (nid > 0) {
        auto pit = optimizedPoses.find(nid);
        if (pit != optimizedPoses.end()) {
          rtabmap::Transform d = pit->second.inverse() * pose;
          double dt = std::hypot(d.x(), d.y());
          sum_t += dt; sum_r += std::abs(d.theta()); max_t = std::max(max_t, dt);
          ++n_moved;
        }
        optimizedPoses[nid] = pose;
      } else {
        tag_poses[nid] = pose;
      }
    }
    links = round_links;
    if (n_moved > 0)
      printf("[lmicp] round %d re-opt: %d robot nodes, mean Δ=%.4f m / %.2f°, max Δ=%.3f m\n",
             round, n_moved, sum_t / n_moved, sum_r / n_moved * 180.0 / M_PI, max_t);

    add_metric("lmicp round %d re-opt: mean dmove %.1f mm / %.2f deg  max %.1f mm",
               round,
               n_moved ? 1000.0 * sum_t / n_moved : 0.0,
               n_moved ? sum_r / n_moved * 180.0 / M_PI : 0.0,
               1000.0 * max_t);
    report_wall_thickness("icp round " + std::to_string(round), optimizedPoses);
  }
  if (icp_dump) std::fclose(icp_dump);
  printf("[lmicp] ────────────────────────────────────────────────────────\n\n");
}

// ---------------------------------------------------------------------------
// assembleSceneFromOptimizedPoses
// ---------------------------------------------------------------------------
// Moves the cleaned base-frame scans into world frame with the final poses.
// per_scan_xyz_    : cleaned endpoints in world frame
// per_scan_origin_ : scan origin XY in world frame
// ---------------------------------------------------------------------------
void WCDatabaseExporterDev::assembleSceneFromOptimizedPoses()
{
  if (per_scan_base_.empty()) clean_scans();
  propagate_semantic_labels(optimizedPoses, "final poses");   // per_scan_sem_ stays aligned with per_scan_xyz_

  int n_scans = 0;
  size_t n_pts = 0;
  for (auto &[nid, base] : per_scan_base_) {
    auto pit = optimizedPoses.find(nid);
    if (pit == optimizedPoses.end()) continue;

    rtabmap::Transform sensor_world = pit->second * scan_local_tf_.at(nid);
    per_scan_origin_[nid] = {sensor_world.x(), sensor_world.y()};

    Eigen::Affine3f T = pit->second.toEigen3f();
    auto &xyz = per_scan_xyz_[nid];
    xyz.reserve(base.size());
    for (const auto &p : base) {
      Eigen::Vector3f w = T * Eigen::Vector3f(p.x, p.y, p.z);
      xyz.emplace_back(w.x(), w.y(), w.z());
    }
    n_pts += xyz.size();
    std::vector<cv::Point3f>().swap(base);  // free base-frame copy as we go
    ++n_scans;
  }
  per_scan_base_.clear();
  printf("[scan] %d scans assembled in world frame (%zu points)\n", n_scans, n_pts);
}

// ---------------------------------------------------------------------------
// dump_grid_scans / merge_grid_scans (WC_DUMP_SCANS, WC_MERGE_SCANS; dev only)
// ---------------------------------------------------------------------------
// Merging a re-recorded room into a recording (2026-11-18): every recording of a
// home sees the same fixed floor tags (AprilTag landmarks), so pipelines/merge.py fits the rigid
// transform between two recordings' map frames from their tags_final.csv.  The
// re-recording's run is made with WC_DUMP_SCANS=1, which saves exactly the scans
// its grid used (after cleaning, semantic labels and the stale check), in its map
// frame.  The base recording's run is made with
//   WC_MERGE_SCANS="<run>/scans_final.bin@tx,ty,yaw[;...]"
// which moves those scans into the base map frame and adds them before the grid
// is built, so the walls get both recordings' passes in one raytrace.
// Merged scans get node ids k * 10,000,000 + their own id (k = 1, 2, ... per
// file); their stamps go to extra_stamp_ (for the grid's persistence tests) and
// their poses to viz_poses_ (path for the furniture fill, overlay).
// File, little endian: "WCSCAN01", int32 n_scans, then per scan: int32 node id,
// float64 stamp, float32 pose x, y, yaw, float32 origin x, y, int32 n,
// n x float32 (x, y, z) world points, n x uint8 semantic group.
void WCDatabaseExporterDev::dump_grid_scans()
{
  const std::string path = output_path_ + "/scans_final.bin";
  FILE *f = std::fopen(path.c_str(), "wb");
  if (!f) { add_metric("scan dump (WC_DUMP_SCANS): could not write %s", path.c_str()); return; }
  std::fwrite("WCSCAN01", 1, 8, f);
  int32_t n_scans = 0;
  for (const auto &kv : per_scan_xyz_) if (per_scan_origin_.count(kv.first)) ++n_scans;
  std::fwrite(&n_scans, sizeof n_scans, 1, f);
  size_t n_pts = 0;
  std::vector<uint8_t> none;
  for (const auto &[nid, pts] : per_scan_xyz_) {
    auto oit = per_scan_origin_.find(nid);
    if (oit == per_scan_origin_.end()) continue;
    auto nit = nodes.find(nid);
    const double stamp = nit != nodes.end() ? nit->second.getStamp() : 0.0;
    auto pit = optimizedPoses.find(nid);
    const float pose[3] = {pit != optimizedPoses.end() ? pit->second.x() : oit->second.x,
                           pit != optimizedPoses.end() ? pit->second.y() : oit->second.y,
                           pit != optimizedPoses.end() ? pit->second.theta() : 0.0f};
    const float org[2] = {oit->second.x, oit->second.y};
    const int32_t id = nid, n = (int32_t)pts.size();
    std::fwrite(&id, sizeof id, 1, f);
    std::fwrite(&stamp, sizeof stamp, 1, f);
    std::fwrite(pose, sizeof(float), 3, f);
    std::fwrite(org, sizeof(float), 2, f);
    std::fwrite(&n, sizeof n, 1, f);
    std::fwrite(pts.data(), sizeof(cv::Point3f), pts.size(), f);
    auto sit = per_scan_sem_.find(nid);
    if (sit != per_scan_sem_.end() && sit->second.size() == pts.size()) {
      std::fwrite(sit->second.data(), 1, pts.size(), f);
    } else {
      none.assign(pts.size(), (uint8_t)kSemUnlabelled);
      std::fwrite(none.data(), 1, none.size(), f);
    }
    n_pts += pts.size();
  }
  std::fclose(f);
  add_metric("scan dump (WC_DUMP_SCANS=1): %d scans, %zu points -> scans_final.bin (for WC_MERGE_SCANS)", n_scans, n_pts);
}

void WCDatabaseExporterDev::merge_grid_scans()
{
  const char *e = std::getenv("WC_MERGE_SCANS");
  if (!e || !*e) return;
  std::stringstream ss(e);
  std::string item;
  int k = 0;
  while (std::getline(ss, item, ';')) {
    if (item.empty()) continue;
    ++k;
    const size_t at = item.rfind('@');
    const std::string file = item.substr(0, at);
    double tx = 0.0, ty = 0.0, yaw = 0.0;
    if (at != std::string::npos && std::sscanf(item.c_str() + at + 1, "%lf,%lf,%lf", &tx, &ty, &yaw) != 3) {
      add_metric("merged recording %d (WC_MERGE_SCANS): bad transform in '%s' — skipped", k, item.c_str());
      continue;
    }
    FILE *f = std::fopen(file.c_str(), "rb");
    char magic[8] = {0};
    int32_t ns = 0;
    if (!f || std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "WCSCAN01", 8) != 0 || std::fread(&ns, sizeof ns, 1, f) != 1) {
      add_metric("merged recording %d (WC_MERGE_SCANS): cannot read %s — skipped", k, file.c_str());
      if (f) std::fclose(f);
      continue;
    }
    const int32_t offset = 10000000 * k;
    const double c = std::cos(yaw), s = std::sin(yaw);
    size_t n_pts = 0;
    int n_ok = 0;
    bool bad = false;
    for (int32_t i = 0; i < ns && !bad; ++i) {
      int32_t id = 0, n = 0;
      double stamp = 0.0;
      float pose[3], org[2];
      if (std::fread(&id, sizeof id, 1, f) != 1 || std::fread(&stamp, sizeof stamp, 1, f) != 1 ||
          std::fread(pose, sizeof(float), 3, f) != 3 || std::fread(org, sizeof(float), 2, f) != 2 ||
          std::fread(&n, sizeof n, 1, f) != 1 || n < 0) { bad = true; break; }
      std::vector<cv::Point3f> pts((size_t)n);
      std::vector<uint8_t> sem((size_t)n);
      if (std::fread(pts.data(), sizeof(cv::Point3f), (size_t)n, f) != (size_t)n ||
          std::fread(sem.data(), 1, (size_t)n, f) != (size_t)n) { bad = true; break; }
      for (auto &p : pts) {
        const double x = c * p.x - s * p.y + tx, y = s * p.x + c * p.y + ty;
        p.x = (float)x; p.y = (float)y;
      }
      const int nid = offset + id;
      per_scan_xyz_[nid] = std::move(pts);
      per_scan_origin_[nid] = cv::Point2f((float)(c * org[0] - s * org[1] + tx), (float)(s * org[0] + c * org[1] + ty));
      if (semantic_) per_scan_sem_[nid] = std::move(sem);
      extra_stamp_[nid] = stamp;
      viz_poses_[nid] = rtabmap::Transform((float)(c * pose[0] - s * pose[1] + tx), (float)(s * pose[0] + c * pose[1] + ty), 0.0f,
                                           0.0f, 0.0f, (float)(pose[2] + yaw));
      n_pts += (size_t)n;
      ++n_ok;
    }
    std::fclose(f);
    printf("[merge] recording %d: %d scans, %zu points from %s\n", k, n_ok, n_pts, file.c_str());
    add_metric("merged recording %d (WC_MERGE_SCANS): %s moved by (%.3f, %.3f m, %.2f deg): %d of %d scans, %zu points, node ids + %d%s",
               k, file.c_str(), tx, ty, yaw * 180.0 / M_PI, n_ok, ns, n_pts, offset, bad ? " — FILE TRUNCATED, rest skipped" : "");
  }
}

void WCDatabaseExporterDev::projectAndColorizePointCloud() {}
void WCDatabaseExporterDev::assemble_colored_point_cloud() {}

// ---------------------------------------------------------------------------
// finalize_and_return_result
// ---------------------------------------------------------------------------
// 1. Build log-odds raytrace occupancy grid (occupied / free / unknown)
// 2. Morphological close to bridge small gaps
// 3. Connected component filter to remove noise blobs
// 4. BFS flood-fill to mark traversable free space
// 5. Save grid PGM + YAML + tag overlay PNG
// ---------------------------------------------------------------------------
void WCDatabaseExporterDev::finalize_and_return_result(Result &result)
{
  if (per_scan_xyz_.empty()) {
    std::cerr << "[finalize] No scan data assembled — cannot build grid\n";
    return;
  }

  // ── 0. Stale-scan check (env WC_STALE_SCANS=1 enables; default off) ─────
  // KP_04 (2026-11-13): after LUCI clock glitches ("LUCI device clock jumped",
  // /rosout) a few depth scans carry data up to ~1.9 s older than their stamp
  // (a buffered frame stamped as new).  Placed at the pose of their stamp
  // they are rotated/shifted and draw ghost walls — also with ground-truth
  // poses, so no pose fix removes them.  Their stamps look normal (bag log
  // lag), so the test uses the content: each scan's wall-band points are
  // placed at the trajectory pose of stamp + dt (dt in [-2, +2] s, final
  // poses interpolated in time) and scored by the share landing within one
  // 5 cm cell of a wall hit by >= 3 scans from other passes (> 10 s away).
  // A scan that fits >= 15 points better at |dt| >= 0.3 s AND fits >= 90 %
  // there (a stale scan drops cleanly onto the walls once re-timed) is left out.
  // GT-checked (scratchpad retime_slam.py / timing_probe.py): KP_04 flags the
  // 8 clock-jump scans (92.4, 450.8, 451.5, 496.7, 529.3, 529.6, 534.1,
  // 534.7 s; best dt -0.6..-1.9 s, same as vs GT; all fit 100 % re-timed).
  // Without the 90 % condition it also dropped 7-22 scans on BK_01/R03 whose
  // stamps are fine (GT poses fit them 96-100 % at dt 0; the SLAM pose was
  // off) and lost a little real wall (R03_03 reference walls missing 7.2 ->
  // 7.9 %).  With it: KP_01 0, BK_01 0, R03_03 0, R03_02 2, KP_02 3 (408 s,
  // a brief SLAM pose error; map unchanged).
  {
    const char *e_st = std::getenv("WC_STALE_SCANS");
    if (!(e_st && std::atoi(e_st) != 0)) {
      add_metric("stale scan check: off (WC_STALE_SCANS=1 enables)");
    } else {
      struct TP { double t, x, y, yaw; };
      std::vector<TP> traj;
      std::map<int, double> stamp_of;
      for (const auto &[nid, T] : optimizedPoses) {
        if (nid <= 0) continue;
        auto nit = nodes.find(nid);
        if (nit == nodes.end()) continue;
        traj.push_back({nit->second.getStamp(), T.x(), T.y(), T.theta()});
        stamp_of[nid] = nit->second.getStamp();
      }
      std::sort(traj.begin(), traj.end(), [](const TP &a, const TP &b) { return a.t < b.t; });
      for (size_t k = 1; k < traj.size(); ++k)
        traj[k].yaw = traj[k - 1].yaw + std::atan2(std::sin(traj[k].yaw - traj[k - 1].yaw), std::cos(traj[k].yaw - traj[k - 1].yaw));
      auto pose_at = [&](double t) {
        if (t <= traj.front().t) return traj.front();
        if (t >= traj.back().t) return traj.back();
        size_t k = std::upper_bound(traj.begin(), traj.end(), t, [](double v, const TP &p) { return v < p.t; }) - traj.begin();
        const TP &a = traj[k - 1], &b = traj[k];
        const double u = (t - a.t) / std::max(1e-9, b.t - a.t);
        return TP{t, a.x + u * (b.x - a.x), a.y + u * (b.y - a.y), a.yaw + u * (b.yaw - a.yaw)};
      };
      // per scan: subsampled wall-band points (0.3-3 m from the sensor) in the base frame of its node pose
      constexpr double kCell = 0.05, kBin = 5.0, kSep = 10.0, kGain = 0.15, kMinDt = 0.3, kMinBest = 0.90;
      constexpr int kMinHit = 3;
      struct SC { int nid; double t; std::vector<cv::Point2f> base; };
      std::vector<SC> sc;
      float bx0 = 1e9f, bx1 = -1e9f, by0 = 1e9f, by1 = -1e9f;
      for (const auto &[nid, pts] : per_scan_xyz_) {
        auto sit = stamp_of.find(nid); auto pit = optimizedPoses.find(nid); auto oit = per_scan_origin_.find(nid);
        if (sit == stamp_of.end() || pit == optimizedPoses.end() || oit == per_scan_origin_.end()) continue;
        const double c = std::cos(pit->second.theta()), s = std::sin(pit->second.theta());
        const double px = pit->second.x(), py = pit->second.y();
        SC v{nid, sit->second, {}};
        int k = 0;
        for (const auto &p : pts) {
          if (p.z < 0.10f || p.z > 1.00f) continue;
          const double r = std::hypot(p.x - oit->second.x, p.y - oit->second.y);
          if (r < 0.3 || r > 3.0) continue;
          if (k++ % 3) continue;
          const double dx = p.x - px, dy = p.y - py;
          v.base.emplace_back((float)(c * dx + s * dy), (float)(-s * dx + c * dy));
          bx0 = std::min(bx0, p.x); bx1 = std::max(bx1, p.x); by0 = std::min(by0, p.y); by1 = std::max(by1, p.y);
        }
        if (v.base.size() >= 100) sc.push_back(std::move(v));
      }
      if (sc.empty() || traj.size() < 10) {
        add_metric("stale scan check: not enough scans/poses — skipped");
      } else {
        bx0 -= 3.0f; by0 -= 3.0f; bx1 += 3.0f; by1 += 3.0f;
        const int NX = (int)((bx1 - bx0) / kCell) + 1, NY = (int)((by1 - by0) / kCell) + 1;
        const double tmin = traj.front().t;
        const int NB = (int)((traj.back().t - tmin) / kBin) + 2;
        // cum[b][cell] = number of scans (in bins 0..b) that hit the cell
        std::vector<uint16_t> cum((size_t)NB * NX * NY, 0);
        auto cidx = [&](double x, double y, int &i) {
          const int cx = (int)((x - bx0) / kCell), cy = (int)((y - by0) / kCell);
          if (cx < 0 || cx >= NX || cy < 0 || cy >= NY) return false;
          i = cx * NY + cy; return true;
        };
        auto place = [&](const SC &v, double t, std::vector<int> &cells) {
          const TP p = pose_at(t);
          const double c = std::cos(p.yaw), s = std::sin(p.yaw);
          cells.clear();
          for (const auto &q : v.base) {
            int i;
            if (cidx(p.x + c * q.x - s * q.y, p.y + s * q.x + c * q.y, i)) cells.push_back(i);
            else cells.push_back(-1);
          }
        };
        std::vector<int> cells;
        for (const auto &v : sc) {
          place(v, v.t, cells);
          std::vector<int> u; for (int i : cells) if (i >= 0) u.push_back(i);
          std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end());
          const int b = std::min(NB - 1, (int)((v.t - tmin) / kBin));
          for (int i : u) cum[(size_t)b * NX * NY + i]++;
        }
        for (int b = 1; b < NB; ++b)
          for (size_t i = 0; i < (size_t)NX * NY; ++i) cum[(size_t)b * NX * NY + i] += cum[(size_t)(b - 1) * NX * NY + i];
        auto fit = [&](const std::vector<int> &cl, int b0, int b1) {
          int n_on = 0;
          for (int i : cl) {
            if (i < 0) continue;
            const int cx = i / NY, cy = i % NY;
            bool on = false;
            for (int ddx = -1; ddx <= 1 && !on; ++ddx)
              for (int ddy = -1; ddy <= 1 && !on; ++ddy) {
                const int x2 = cx + ddx, y2 = cy + ddy;
                if (x2 < 0 || x2 >= NX || y2 < 0 || y2 >= NY) continue;
                const size_t j = (size_t)x2 * NY + y2;
                const int tot = cum[(size_t)(NB - 1) * NX * NY + j];
                const int near = cum[(size_t)b1 * NX * NY + j] - (b0 > 0 ? cum[(size_t)(b0 - 1) * NX * NY + j] : 0);
                on = tot - near >= kMinHit;
              }
            n_on += on;
          }
          return (double)n_on / std::max<size_t>(1, cl.size());
        };
        std::vector<std::tuple<int, double, double, double, double>> flagged;   // nid, t, f0, fbest, dt
        for (const auto &v : sc) {
          const int b0 = std::max(0, (int)((v.t - tmin - kSep) / kBin)), b1 = std::min(NB - 1, (int)((v.t - tmin + kSep) / kBin));
          place(v, v.t, cells);
          const double f0 = fit(cells, b0, b1);
          if (f0 > 1.0 - kGain) continue;            // cannot gain enough: skip the search
          double fb = f0, db = 0.0;
          for (int k = -20; k <= 20; ++k) {
            if (k == 0) continue;
            place(v, v.t + 0.1 * k, cells);
            const double f = fit(cells, b0, b1);
            if (f > fb) { fb = f; db = 0.1 * k; }
          }
          if (fb - f0 > kGain && std::fabs(db) >= kMinDt && fb >= kMinBest) flagged.emplace_back(v.nid, v.t - tmin, f0, fb, db);
        }
        std::string list;
        for (const auto &[nid, t, f0, fb, dt] : flagged) {
          per_scan_xyz_.erase(nid); per_scan_origin_.erase(nid); per_scan_sem_.erase(nid);
          char buf[96];
          snprintf(buf, sizeof buf, "%s%d@%.1fs %.0f->%.0f%% at %+.1fs", list.empty() ? "" : ", ", nid, t, f0 * 100, fb * 100, dt);
          list += buf;
        }
        printf("[grid] stale scan check: %zu of %zu scans left out\n", flagged.size(), sc.size());
        add_metric("stale scan check (WC_STALE_SCANS=1): %zu of %zu scans left out (fit to other passes' walls gains > %.0f points at |dt| >= %.1f s, to >= %.0f%%)%s%s",
                   flagged.size(), sc.size(), kGain * 100, kMinDt, kMinBest * 100, flagged.empty() ? "" : ": ", list.c_str());
      }
    }
  }

  // ── 0b. Merging recordings (dev only) ─────────────────────────────────────
  // WC_DUMP_SCANS=1 saves the scans that go into this grid (after the stale
  // check); WC_MERGE_SCANS appends other recordings' saved scans, moved into
  // this map frame, so their passes count with this recording's in one grid.
  if (const char *e = std::getenv("WC_DUMP_SCANS"); e && std::atoi(e) != 0) dump_grid_scans();
  merge_grid_scans();

  std::string path = output_path_;
  // Grid file name (env WC_GRID_NAME, default = the run timestamp): names
  // grid/<name>.pgm, .yaml and _tags.png; the run folder keeps its timestamp.
  std::string grid_name = timestamp_;
  if (const char *e = std::getenv("WC_GRID_NAME")) {
    std::string n = e;
    for (char &ch : n) if (ch == '/' || ch == ' ') ch = '_';
    if (!n.empty()) grid_name = n;
  }
  add_metric("grid name: %s (WC_GRID_NAME)", grid_name.c_str());

  constexpr float kRes = 0.025f;
  constexpr float kPad = 1.0f;

  // ── 1. Align walls with the grid axes BEFORE rasterizing ─────────────────
  // The old step 7 rotated the finished raster (PCA angle, INTER_NEAREST):
  // walls at an arbitrary angle were staircased once when rasterized and
  // resampled again by the rotation -> jagged, uneven walls.  Instead, find
  // the dominant wall direction from the wall-band points and rasterize once
  // in a frame where walls run along cell rows/columns.  Points stay in world
  // frame (PCD unchanged); only grid indexing and the overlay are rotated.
  // Env WC_GRID_ALIGN: 0 (default) = no rotation, the grid stays in the map
  // frame (the saved YAML origin has no yaw, so a rotated grid does not line
  // up with the live map frame); 1 = align to the dominant wall direction
  // before rasterizing; pca = old post-raster PCA rotation (step 7).
  int kGridAlign = 0;
  if (const char *e = std::getenv("WC_GRID_ALIGN"))
    kGridAlign = std::string(e) == "pca" ? 2 : (std::atoi(e) != 0 ? 1 : 0);
  const bool kAlignBeforeRaster = kGridAlign == 1;
  double align_rad = 0.0;
  if (kGridAlign == 0)
    add_metric("grid alignment: rotated 0.00 deg (off: grid in the map frame; WC_GRID_ALIGN=1 aligns to walls, WC_GRID_ALIGN=pca old PCA rotation)");
  if (kAlignBeforeRaster) {
    // Coarse 5 cm wall-band hit image; gradient directions of a wall image
    // cluster at the wall normals, which repeat every 90 deg in a rectilinear
    // building -> circular mean of 4*phi gives the dominant direction.
    float bx0 = 1e9f, bx1 = -1e9f, by0 = 1e9f, by1 = -1e9f;
    for (const auto &[nid, pts] : per_scan_xyz_)
      for (size_t k = 0; k < pts.size(); k += 4) {
        const auto &p = pts[k];
        if (p.z < 0.10f || p.z > 1.00f) continue;
        bx0 = std::min(bx0, p.x); bx1 = std::max(bx1, p.x);
        by0 = std::min(by0, p.y); by1 = std::max(by1, p.y);
      }
    constexpr float kA = 0.05f;
    const int aw = (int)((bx1 - bx0) / kA) + 3, ah = (int)((by1 - by0) / kA) + 3;
    cv::Mat cnt(ah, aw, CV_32F, cv::Scalar(0));
    for (const auto &[nid, pts] : per_scan_xyz_)
      for (size_t k = 0; k < pts.size(); k += 4) {
        const auto &p = pts[k];
        if (p.z < 0.10f || p.z > 1.00f) continue;
        cnt.at<float>((int)((p.y - by0) / kA) + 1, (int)((p.x - bx0) / kA) + 1) += 1.0f;
      }
    cv::Mat img, gx, gy;
    cv::min(cnt, cv::Scalar(20.0), img);  // cap so dense spots don't dominate
    cv::GaussianBlur(img, img, cv::Size(3, 3), 0);
    cv::Sobel(img, gx, CV_32F, 1, 0, 3);
    cv::Sobel(img, gy, CV_32F, 0, 1, 3);
    double s4 = 0.0, c4 = 0.0;
    for (int r = 0; r < ah; ++r)
      for (int c = 0; c < aw; ++c) {
        const double a = gx.at<float>(r, c), b = gy.at<float>(r, c);
        const double m = std::hypot(a, b);
        if (m < 1e-3) continue;
        const double phi = std::atan2(b, a);
        s4 += m * std::sin(4.0 * phi);
        c4 += m * std::cos(4.0 * phi);
      }
    align_rad = -0.25 * std::atan2(s4, c4);  // rotate wall normals onto the axes
    // Landscape: if the aligned map is taller than wide, add a quarter turn
    // (exact for a coordinate rotation, unlike rotating a raster).
    {
      const double ca = std::cos(align_rad), sa = std::sin(align_rad);
      float ux0 = 1e9f, ux1 = -1e9f, uy0 = 1e9f, uy1 = -1e9f;
      for (const auto &[nid, pts] : per_scan_xyz_)
        for (size_t k = 0; k < pts.size(); k += 16) {
          const auto &p = pts[k];
          const float u = (float)(ca * p.x - sa * p.y), v = (float)(sa * p.x + ca * p.y);
          ux0 = std::min(ux0, u); ux1 = std::max(ux1, u); uy0 = std::min(uy0, v); uy1 = std::max(uy1, v);
        }
      if (uy1 - uy0 > ux1 - ux0) align_rad -= M_PI / 2.0;
    }
    printf("[grid] wall alignment: rotating %.2f deg before rasterizing\n", align_rad * 180.0 / M_PI);
    add_metric("grid alignment: rotated %.2f deg onto grid axes before rasterizing (dominant wall direction)",
               align_rad * 180.0 / M_PI);
  }
  const float rot_c = (float)std::cos(align_rad), rot_s = (float)std::sin(align_rad);
  auto rot = [&](float x, float y) { return cv::Point2f(rot_c * x - rot_s * y, rot_s * x + rot_c * y); };

  float xmin=1e9f, xmax=-1e9f, ymin=1e9f, ymax=-1e9f;
  for (const auto &[nid, pts] : per_scan_xyz_)
    for (const auto &p : pts) {
      const cv::Point2f q = rot(p.x, p.y);
      xmin=std::min(xmin,q.x); xmax=std::max(xmax,q.x);
      ymin=std::min(ymin,q.y); ymax=std::max(ymax,q.y);
    }
  for (const auto &[nid, o] : per_scan_origin_) {
    const cv::Point2f q = rot(o.x, o.y);
    xmin=std::min(xmin,q.x); xmax=std::max(xmax,q.x);
    ymin=std::min(ymin,q.y); ymax=std::max(ymax,q.y);
  }
  xmin -= kPad; ymin -= kPad; xmax += kPad; ymax += kPad;

  int gw = (int)std::ceil((xmax - xmin) / kRes) + 1;
  int gh = (int)std::ceil((ymax - ymin) / kRes) + 1;

  std::vector<int8_t> grid(gw * gh, -1);

  // World (x, y) -> cell, in the aligned frame.
  auto to_cell = [&](float x, float y, int &cx_, int &cy_) {
    const cv::Point2f q = rot(x, y);
    cx_ = (int)((q.x - xmin) / kRes);
    cy_ = (int)((q.y - ymin) / kRes);
  };

  // ── Semantic cell groups ──────────────────────────────────────────────
  // Majority group per cell from the labelled wall-band points (>= kSemCellMin
  // labelled votes, >= kSemCellShare of them; 0 = none).  Furniture cells are
  // handled per env WC_SEM_FURNITURE (one switch; furniture stays an obstacle):
  //   fill (default) = protect + close gaps between furniture cells (legs,
  //                    table edge, chair frames) up to kSemCloseCells wide, never
  //                    within kSemPathClear of the chair path, so a table or a
  //                    row of chairs is one obstacle.  A morphological close, not
  //                    a convex hull: on KP_02 a hull would fill the interior of
  //                    a partition-walled area and the notches of a curved desk,
  //   protect        = furniture cells survive the CC filter, and an elongated
  //                    thick core that is mostly furniture (bench, desk run)
  //                    is not thinned like a thick wall,
  //   off            = labels only drawn in the overlay.
  constexpr int    kSemCellMin   = 3;
  constexpr double kSemCellShare = 0.5;
  int sem_furn_mode = 2;   // 0 off, 1 protect, 2 fill
  if (const char *e = std::getenv("WC_SEM_FURNITURE")) {
    const std::string m = e;
    sem_furn_mode = m == "off" || m == "0" ? 0 : m == "protect" ? 1 : 2;
  }
  if (!semantic_) sem_furn_mode = 0;
  std::vector<uint8_t> sem_cell;      // majority group per cell (grid orientation, row 0 = min y)
  std::vector<uint8_t> sem_protect;   // furniture cells / filled hulls kept by CC filter and thinning
  std::vector<uint8_t> sem_filled;    // cells set occupied by the furniture hull fill
  if (semantic_) {
    const size_t N = (size_t)gw * gh;
    std::vector<std::array<uint16_t, kSemCount>> v(N);
    for (auto &a : v) a.fill(0);
    for (const auto &[nid, pts] : per_scan_xyz_) {
      auto sit = per_scan_sem_.find(nid);
      if (sit == per_scan_sem_.end() || sit->second.size() != pts.size()) continue;
      for (size_t k = 0; k < pts.size(); ++k) {
        const auto &p = pts[k];
        const uint8_t g = sit->second[k];
        if (g == kSemUnlabelled || p.z < 0.10f || p.z > 1.00f) continue;
        int cx, cy;
        to_cell(p.x, p.y, cx, cy);
        if (cx < 0 || cx >= gw || cy < 0 || cy >= gh) continue;
        auto &c = v[(size_t)cy * gw + cx][g];
        if (c < 65535) ++c;
      }
    }
    sem_cell.assign(N, 0);
    sem_protect.assign(N, 0);
    sem_filled.assign(N, 0);
    for (size_t i = 0; i < N; ++i) {
      int best = 0, tot = 0;
      for (int g = 1; g < kSemCount; ++g) { tot += v[i][g]; if (v[i][g] > v[i][best]) best = g; }
      if (best && tot >= kSemCellMin && v[i][best] >= kSemCellShare * tot) sem_cell[i] = (uint8_t)best;
      if (sem_furn_mode >= 1 && sem_cell[i] == kSemFurniture) sem_protect[i] = 1;
    }
  }

  // Grid mode: 1 = direct projection (every cleaned point marks its cell),
  //            0 = range-weighted log-odds raytrace + morph / CC / flood fill.
#define WC_GRID_DIRECT_PROJECTION 0
#if WC_GRID_DIRECT_PROJECTION
  // ── 2. Direct projection ("smash to ground") ──────────────────────────
  // Every cleaned scan point (already cropped to z in [0.05, 2.0] and 2D-ROR
  // filtered in clean_scans) marks its XY cell occupied.  No free space, no
  // morphology, no blob filter, no flood fill.
  {
    size_t n_proj = 0;
    for (const auto &[nid, pts] : per_scan_xyz_)
      for (const auto &p : pts) {
        int cx, cy;
        to_cell(p.x, p.y, cx, cy);
        if (cx < 0 || cx >= gw || cy < 0 || cy >= gh) continue;
        grid[cy * gw + cx] = 100;
        ++n_proj;
      }
    printf("[grid] %d × %d cells  (%.1f × %.1f m)  direct projection of %zu cleaned points\n",
           gw, gh, gw * kRes, gh * kRes, n_proj);
    add_metric("grid mode: direct projection (raytrace/morph/CC/flood-fill disabled)");
  }

#else  // ── range-weighted raytrace + post-filtering pipeline ──────────────
  // ── 2. Log-odds raytrace ──────────────────────────────────────────────
  // Each ray from sensor origin to scan endpoint updates a log-odds grid:
  //   free cells along the ray   → subtract kLogFreeMiss  (evidence of free space)
  //   wall-band endpoint hit     → add    kLogOccHit · w(r) (evidence of occupancy)
  // Cells must accumulate consistent evidence across many scans before being
  // classified — this suppresses noise and produces clean, 1-cell-wide walls.
  //
  // Range weighting: stereo depth noise grows steeply with range (09-29-2.db
  // wall spread 8.6 mm from < 1.3 m vs 24.4 mm from > 1.9 m), so a hit's vote
  // is w(r) = min(1, (kHitRangeRef / r)^2): full at ≤ 1 m, ~1/6 at 2.5 m.
  // Near views then set where a wall is; stray far hits need several agreeing
  // votes before they paint a cell.  Free-space updates are unweighted.
  constexpr float kWallZlo    = 0.10f, kWallZhi = 1.00f;
  constexpr float kLogOccHit  =  2.00f;  // occupied evidence per full-weight hit
  // 13:1 ratio — single-hit cells survive more free rays at 2.5 cm resolution.
  // A cell stays occupied when > miss/(hit*w + miss) of the rays reaching it end
  // there: 7% at <= 1 m.  Depth noise puts more than that in the cell in front
  // of a surface, so edges sit 1-2 cells out into the room (passage widths vs
  // tape, 2026-11-17).  WC_FREE_MISS overrides (default 0.15).
  float kLogFreeMiss = 0.15f;
  if (const char *e = std::getenv("WC_FREE_MISS")) kLogFreeMiss = std::atof(e);
  constexpr float kLogClamp   =  8.0f;   // prevent saturation
  constexpr float kHitRangeRef=  1.0f;   // m, range at/below which a hit has full weight
  // Height-aware free space: occupancy is kept in kLayers height layers of
  // kLayerH over the wall band.  Each free cell along a ray is cleared only in
  // the layer the ray actually passes through there (height interpolated from
  // the camera at kSensorZ to the endpoint), and hits go to the layer of their
  // own height.  A ray over a tabletop or under a chair seat no longer erases
  // it; rays outside the band (e.g. to the floor) clear nothing.  A cell is
  // occupied if any layer is, free if some layer is free and none occupied.
  // kHeightAwareFree = false → one layer, rays at any height clear the whole
  // 2D path (previous behaviour, identical results).
  // DISABLED: on 10-07-03 / 10-08-01 it grew occupied area +77% — a cell is
  // occupied if ANY of 9 layers is, and each layer is cleared only by the few
  // rays at that height, so wall scatter survives.  Replaced by the height
  // veto below, which keeps the 2D grid (same wall trimming) and only stops
  // rays that pass clearly over/under a cell's solidly observed hits.
  constexpr bool  kHeightAwareFree = false;
  constexpr float kSensorZ = 0.12f;   // m in base_link; tf_static camera links z 0.107–0.122
  constexpr float kLayerH  = 0.10f;
  constexpr int   kLayers  = kHeightAwareFree ? (int)((kWallZhi - kWallZlo) / kLayerH + 0.5f) : 1;
  // Height veto (furniture protection): a free update is skipped when the
  // cell has >= kVetoMinW weighted hits and the ray passes more than
  // kVetoMargin above the highest or below the lowest hit in that cell — the
  // ray went over a tabletop / under a seat in 3D.  Walls (hits at all
  // heights) and sparse speckles (little evidence) are cleared as before.
  constexpr bool  kHeightVeto  = true;
  constexpr float kVetoMinW    = 2.0f;   // ≈ 2 full-weight hits (≈ 12 hits from 2.5 m)
  constexpr float kVetoMargin  = 0.05f;  // m
  // The veto's height range is the 10th–90th percentile of the cell's
  // wall-band hit heights (2 cm histogram), not min–max.  A ledge at ~0.75 m
  // jutting 12–15 cm out of most outer walls (10-12-01, user-confirmed) got a
  // few stray low points from the wall's foot in its cells; min–max then
  // spanned 0.05–0.80 m, rays under the ledge were never vetoed and the
  // ledge footprint came out as a hollow free strip.  Percentiles ignore those
  // strays (Python replica analysis/grid_sim.py, 10-12-01: strip under the C2–D2
  // ledge filled, +534/-81 occupied cells, rest of the map unchanged).
  constexpr bool  kVetoPercentile = true;
  constexpr float kVetoLoPct = 0.10f, kVetoHiPct = 0.90f;
  constexpr float kVetoZBin  = 0.02f;
  constexpr int   kVetoNZ    = (int)((kWallZhi - kWallZlo) / kVetoZBin + 0.5f);   // 45 bins
  // Close-range evidence wins (furniture keep): a cell hit >= kKeepMinHits
  // times from < kNearR by >= kKeepMinScans different scans stays occupied
  // whatever the free rays say.  Near points are precise (~4 mm at < 1.3 m),
  // so they sit on real surfaces; wall scatter comes mostly from far points
  // and is still trimmed.  The veto alone missed furniture seen mainly from
  // 1.5–2.5 m (low hit weight) and objects with gaps (chairs, table legs).
  // Keeps walls the chair drove along close to (e.g. the long E3–I3 wall on
  // 10-08-01: 4 cells with it, 1 cell with gaps without).  It does not catch
  // objects seen only from 1.2–2.2 m — the height-span keep below does.
  // WC_NEAR_KEEP=0 disables, WC_NEAR_KEEP_HITS overrides kKeepMinHits (passage-width
  // tests 2026-11-17: the keep also holds the noise rim in front of near walls).
  bool  kNearKeep = true;
  if (const char *e = std::getenv("WC_NEAR_KEEP")) kNearKeep = std::atoi(e) != 0;
  constexpr float kNearR        = 1.3f;  // m
  int   kKeepMinHits  = 8;
  if (const char *e = std::getenv("WC_NEAR_KEEP_HITS")) kKeepMinHits = std::atoi(e);
  // WC_NEAR_KEEP_FRAC (default 0 = off): also require that >= this share of the
  // close-range (< kNearR) rays reaching the cell end in it.  A wall stops nearly
  // all of them, a chair leg a good share; the noise rim in front of a surface is
  // mostly passed through on the way to it, but gets plenty of close hits too
  // (KP_02: the keep held 1.1 m2 even at >= 64 hits).
  float kNearKeepFrac = 0.0f;
  if (const char *e = std::getenv("WC_NEAR_KEEP_FRAC")) kNearKeepFrac = std::atof(e);
  constexpr int   kKeepMinScans = 3;
  // Height-span keep (objects at one height): a cell with >= kSpanMinHits
  // wall-band hits from >= kSpanMinScans scans, all within kSpanMaxDz of
  // height, stays occupied — tabletops, shelves, low boxes are thin in z and
  // get cleared by rays skimming just over/under them.  Wall scatter has hits
  // spread over the whole band (median 0.48 m) and is still trimmed.
  // Chosen on 10-08-01 against user-marked features (median span 2–10 cm vs
  // 48 cm for unwanted fringe); these cells are also exempt from the CC filter.
  bool  kSpanKeep = true;   // WC_SPAN_KEEP=0 disables
  if (const char *e = std::getenv("WC_SPAN_KEEP")) kSpanKeep = std::atoi(e) != 0;
  constexpr int   kSpanMinHits  = 15;
  constexpr int   kSpanMinScans = 5;
  constexpr float kSpanMaxDz    = 0.12f;  // m
  // ...and seen over >= kSpanMinSeconds between first and last hit: furniture
  // is seen again on later passes, a person walking by is not.  On 10-08-01 the
  // user's features span a median 231 s; the shin-height dashes in I5/J5 (a
  // passer-by) span 2 s.  10 s keeps 88% of feature cells, drops 95% of those.
  constexpr double kSpanMinSeconds = 10.0;
  // WC_SPAN_KEEP_FRAC (default 0 = off; 2026-11-18, passage widths): also
  // require that >= this share of the rays reaching the cell AT THE OBJECT'S
  // HEIGHT (within kSpanBandMargin of the cell's hit z range) end in it.  The
  // noise rim in front of a tabletop / bed / shelf edge is thin in z too and
  // gets >= 15 hits, but most rays at that height pass through it on their way
  // to the real edge.  KP_02: the keep holds furniture passages ~7 cm narrow;
  // switching it off loses 0.16 m2 of real objects.  WC_SPAN_DEBUG=path.csv
  // writes the candidate cells (PGM col,row, hits, in-band passes, ...).
  float kSpanKeepFrac = 0.0f;
  if (const char *e = std::getenv("WC_SPAN_KEEP_FRAC")) kSpanKeepFrac = std::atof(e);
  const char *span_debug = std::getenv("WC_SPAN_DEBUG");
  // WC_SPAN_PEAK (default 0 = off): a span-keep cell must have >= this share of
  // the hits of the densest cell within 2 cells (5 cm).  An object's densest
  // cells always pass, so the keep can trim an object's rim but never delete
  // it.  KP_02 dump (dev_63): hit share at the object's height and "passing
  // rays end within 10 cm" did not separate real objects from the rim (medians
  // 0.15 vs 0.11, 0.80 vs 0.84); this did best (0.45 vs 0.27).
  float kSpanPeak = 0.0f;
  if (const char *e = std::getenv("WC_SPAN_PEAK")) kSpanPeak = std::atof(e);
  // WC_NEAR_PEAK (default 0 = off): the same density test for the near-range
  // keep, which holds the noise rim in front of furniture the chair drove
  // close to (furniture is protected from wall thinning, so nothing else trims it).
  float kNearPeak = 0.0f;
  if (const char *e = std::getenv("WC_NEAR_PEAK")) kNearPeak = std::atof(e);
  // max of all_hits over the 5x5 neighbourhood (filled when a peak test is on)
  std::vector<uint16_t> hits_max5;
  constexpr float kSpanBandMargin = 0.03f;  // m
  std::vector<uint8_t> feature_keep((size_t)gw * gh, 0);
  std::vector<float> cell_zlo, cell_hw;   // per-cell hit-height p10 and hit weight (ledge detection, step 7)
  std::vector<float> min_hit_r(gw * gh, 1e9f);  // nearest range that hit each cell (for metrics)
  std::vector<double> t_first, t_last;   // first / last time each cell was hit (s); also the CC filter's furniture persistence test
  double sum_w = 0.0;
  size_t n_hits = 0, n_free_upd = 0, n_free_protected = 0, n_free_outside = 0, n_free_vetoed = 0;
  {
    const size_t N = (size_t)gw * gh;
    // Pass 1: per-cell hit weight and hit height range (veto), and close-range
    // hit / scan counts (near keep).
    std::vector<float> hz_min, hz_max, hw;
    std::vector<float> veto_lo, veto_hi;   // height range the veto protects (percentiles or min/max)
    std::vector<uint32_t> zhist;           // per-cell wall-band height histogram (veto percentiles)
    std::vector<uint16_t> near_hits, near_scans, all_hits, all_scans;
    std::vector<uint16_t> near_pass;   // close-range rays that passed through (WC_NEAR_KEEP_FRAC)
    if (kNearKeep && kNearKeepFrac > 0.0f) near_pass.assign(N, 0);
    std::vector<uint32_t> band_pass;   // rays that passed through at the cell's hit height (WC_SPAN_KEEP_FRAC)
    std::vector<uint32_t> band_near;   // ...of them, rays that ended <= kRimCells further on (debug)
    constexpr int kRimCells = 4;       // 10 cm
    if (kSpanKeep && (kSpanKeepFrac > 0.0f || span_debug)) band_pass.assign(N, 0);
    if (kSpanKeep && span_debug) band_near.assign(N, 0);
    std::vector<uint32_t> near_last, all_last;
    if (kHeightVeto || kNearKeep || kSpanKeep) {
      hz_min.assign(N, 1e9f); hz_max.assign(N, -1e9f); hw.assign(N, 0.0f);
      near_hits.assign(N, 0); near_scans.assign(N, 0); near_last.assign(N, 0);
      all_hits.assign(N, 0); all_scans.assign(N, 0); all_last.assign(N, 0);
      t_first.assign(N, 1e18); t_last.assign(N, -1e18);
      if (kHeightVeto && kVetoPercentile) zhist.assign(N * kVetoNZ, 0);
      uint32_t sno = 0;
      for (const auto &[nid, pts] : per_scan_xyz_) {
        auto oit = per_scan_origin_.find(nid);
        if (oit == per_scan_origin_.end()) continue;
        ++sno;
        auto nit = nodes.find(nid);
        auto xit = extra_stamp_.find(nid);
        const double stamp = nit != nodes.end() ? nit->second.getStamp() : (xit != extra_stamp_.end() ? xit->second : 0.0);
        for (const auto &p : pts) {
          if (p.z < kWallZlo || p.z > kWallZhi) continue;
          int hcx, hcy;
          to_cell(p.x, p.y, hcx, hcy);
          if (hcx < 0 || hcx >= gw || hcy < 0 || hcy >= gh) continue;
          const float r = std::hypot(p.x - oit->second.x, p.y - oit->second.y);
          const size_t i = (size_t)hcy * gw + hcx;
          hw[i] += r > kHitRangeRef ? (kHitRangeRef / r) * (kHitRangeRef / r) : 1.0f;
          hz_min[i] = std::min(hz_min[i], p.z);
          hz_max[i] = std::max(hz_max[i], p.z);
          if (!zhist.empty())
            ++zhist[i * kVetoNZ + std::min(kVetoNZ - 1, (int)((p.z - kWallZlo) / kVetoZBin))];
          if (all_hits[i] < 65535) ++all_hits[i];
          t_first[i] = std::min(t_first[i], stamp);
          t_last[i]  = std::max(t_last[i], stamp);
          if (all_last[i] != sno) { all_last[i] = sno; if (all_scans[i] < 65535) ++all_scans[i]; }
          if (r < kNearR) {
            if (near_hits[i] < 65535) ++near_hits[i];
            if (near_last[i] != sno) { near_last[i] = sno; if (near_scans[i] < 65535) ++near_scans[i]; }
          }
        }
      }
    }
    if (kHeightVeto) {
      if (kVetoPercentile) {
        veto_lo.assign(N, 1e9f); veto_hi.assign(N, -1e9f);
        for (size_t i = 0; i < N; ++i) {
          const uint32_t *h = &zhist[i * kVetoNZ];
          uint64_t tot = 0;
          for (int b = 0; b < kVetoNZ; ++b) tot += h[b];
          if (tot == 0) continue;
          uint64_t acc = 0;
          bool have_lo = false;
          for (int b = 0; b < kVetoNZ; ++b) {
            acc += h[b];
            if (!have_lo && acc >= kVetoLoPct * tot) { veto_lo[i] = kWallZlo + b * kVetoZBin; have_lo = true; }
            if (acc >= kVetoHiPct * tot) { veto_hi[i] = kWallZlo + (b + 1) * kVetoZBin; break; }
          }
        }
        std::vector<uint32_t>().swap(zhist);
      } else {
        veto_lo = hz_min; veto_hi = hz_max;
      }
      cell_zlo = veto_lo;
    }
    cell_hw = hw;
    std::vector<float> lo(N * kLayers, 0.0f);  // log-odds per cell and layer, init = unknown
    // Own-scan hit protection (as in OctoMap): a scan's rays never clear a
    // cell (layer) the same scan hit.  Otherwise a scan's noisy points behind
    // a wall send rays through that wall's cells and erode it — worst for far,
    // weakly-weighted walls.  Rays from other scans can still clear it.
    std::vector<uint32_t> hit_stamp(N * kLayers, 0);
    uint32_t scan_no = 0;

    // Layer of a height; -1 = outside the wall band (height-aware mode only).
    auto layer_of = [&](float z) -> int {
      if (!kHeightAwareFree) return 0;
      if (z < kWallZlo || z >= kWallZhi) return -1;
      return std::min(kLayers - 1, (int)((z - kWallZlo) / kLayerH));
    };

    // f(x, y, step, n_steps): step 0 = ray origin, step n_steps = endpoint.
    auto bresenham = [&](int x0, int y0, int x1, int y1, auto &&f) {
      int dx = std::abs(x1-x0), dy = std::abs(y1-y0);
      int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
      int err = dx - dy;
      const int n = std::max(dx, dy);
      for (int i = 0;; ++i) {
        f(x0, y0, i, n);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 > -dy) { err -= dy; x0 += sx; }
        if (e2 <  dx) { err += dx; y0 += sy; }
      }
    };

    for (const auto &[nid, pts] : per_scan_xyz_) {
      auto oit = per_scan_origin_.find(nid);
      if (oit == per_scan_origin_.end()) continue;
      int ocx, ocy;
      to_cell(oit->second.x, oit->second.y, ocx, ocy);
      if (ocx < 0 || ocx >= gw || ocy < 0 || ocy >= gh) continue;

      ++scan_no;
      for (const auto &p : pts) {
        if (p.z < kWallZlo || p.z > kWallZhi) continue;
        int hcx, hcy;
        to_cell(p.x, p.y, hcx, hcy);
        const int l = std::max(0, layer_of(std::min(p.z, kWallZhi - 1e-4f)));
        if (hcx >= 0 && hcx < gw && hcy >= 0 && hcy < gh) hit_stamp[l * N + hcy * gw + hcx] = scan_no;
      }

      for (const auto &p : pts) {
        int ecx, ecy;
        to_cell(p.x, p.y, ecx, ecy);
        if (ecx < 0 || ecx >= gw || ecy < 0 || ecy >= gh) continue;
        bool wall_hit = (p.z >= kWallZlo && p.z <= kWallZhi);
        const float r = std::hypot(p.x - oit->second.x, p.y - oit->second.y);
        const float w = r > kHitRangeRef ? (kHitRangeRef / r) * (kHitRangeRef / r) : 1.0f;

        bresenham(ocx, ocy, ecx, ecy, [&](int cx, int cy, int step, int n_steps) {
          if (cx < 0 || cx >= gw || cy < 0 || cy >= gh) return;
          const size_t idx = (size_t)cy * gw + cx;
          if (cx == ecx && cy == ecy) {
            if (wall_hit) {
              const int l = std::max(0, layer_of(std::min(p.z, kWallZhi - 1e-4f)));
              float &v = lo[l * N + idx];
              v = std::min(v + kLogOccHit * w, kLogClamp);
              min_hit_r[idx] = std::min(min_hit_r[idx], r);
              sum_w += w;
              ++n_hits;
            }
            return;
          }
          const float t = n_steps > 0 ? (float)step / n_steps : 1.0f;
          const float zr = kSensorZ + t * (p.z - kSensorZ);  // ray height at this cell
          if (!band_pass.empty() && zr >= hz_min[idx] - kSpanBandMargin && zr <= hz_max[idx] + kSpanBandMargin) {
            ++band_pass[idx];
            if (!band_near.empty() && n_steps - step <= kRimCells) ++band_near[idx];
          }
          if (kHeightVeto && hw[idx] >= kVetoMinW &&
              (zr > veto_hi[idx] + kVetoMargin || zr < veto_lo[idx] - kVetoMargin)) {
            ++n_free_vetoed;
            return;
          }
          const int l = layer_of(zr);
          if (l < 0) { ++n_free_outside; return; }
          if (hit_stamp[l * N + idx] == scan_no) {
            ++n_free_protected;
          } else {
            float &v = lo[l * N + idx];
            v = std::max(v - kLogFreeMiss, -kLogClamp);
            ++n_free_upd;
            if (!near_pass.empty() && r < kNearR && near_pass[idx] < 65535) ++near_pass[idx];
          }
        });
      }
    }

    for (size_t i = 0; i < N; ++i) {
      bool occ = false, fr = false;
      for (int l = 0; l < kLayers; ++l) {
        const float v = lo[l * N + i];
        if (v > 0.0f) occ = true;
        else if (v < 0.0f) fr = true;
      }
      if      (occ) grid[i] = 100;
      else if (fr)  grid[i] = 0;
      // no evidence in any layer → stays unknown (-1)
    }
    if ((kNearPeak > 0.0f || kSpanPeak > 0.0f) && !all_hits.empty()) {
      hits_max5.assign(N, 0);
      for (int cy = 0; cy < gh; ++cy)
        for (int cx = 0; cx < gw; ++cx) {
          uint16_t mx = 0;
          for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
              const int x = cx + dx, y = cy + dy;
              if (x >= 0 && x < gw && y >= 0 && y < gh) mx = std::max(mx, all_hits[(size_t)y * gw + x]);
            }
          hits_max5[(size_t)cy * gw + cx] = mx;
        }
    }
    if (kNearKeep) {
      size_t n_kept = 0, n_near_rim = 0;
      for (size_t i = 0; i < N; ++i)
        if (grid[i] != 100 && near_hits[i] >= kKeepMinHits && near_scans[i] >= kKeepMinScans &&
            t_last[i] - t_first[i] >= kSpanMinSeconds &&   // same persistence test: people pass close too
            (near_pass.empty() || near_hits[i] >= kNearKeepFrac * (float)(near_hits[i] + near_pass[i]))) {
          if (kNearPeak > 0.0f && all_hits[i] < kNearPeak * hits_max5[i]) { ++n_near_rim; continue; }
          grid[i] = 100;
          ++n_kept;
        }
      if (kNearPeak > 0.0f)
        add_metric("grid near-range keep rim test (WC_NEAR_PEAK): %zu candidate cells with < %.2f of the hits of the densest cell within 5 cm not kept",
                   n_near_rim, kNearPeak);
      printf("[grid] near-range keep: %zu cells restored as occupied\n", n_kept);
      add_metric("grid near-range keep: %zu cells (%.2f m2) kept occupied (>= %d hits from < %.1f m by >= %d scans, hit share of close rays >= %.2f)",
                 n_kept, n_kept * (double)kRes * kRes, kKeepMinHits, kNearR, kKeepMinScans, kNearKeepFrac);
    }
    if (kSpanKeep) {
      size_t n_kept = 0, n_flag = 0, n_transient = 0, n_passed = 0;
      FILE *dbg = span_debug ? std::fopen(span_debug, "w") : nullptr;
      if (dbg) {
        // every hit cell: span candidates are the rows with cand=1
        std::fprintf(dbg, "col,row,hits,hw,band_pass,band_near,near_hits,zmin,zmax,grid_before,cand,kept\n");
        for (size_t i = 0; i < N; ++i) {
          if (all_hits[i] == 0) continue;
          const bool cand = all_hits[i] >= kSpanMinHits && all_scans[i] >= kSpanMinScans &&
                            hz_max[i] - hz_min[i] <= kSpanMaxDz && t_last[i] - t_first[i] >= kSpanMinSeconds;
          const bool pass_ok = band_pass.empty() || kSpanKeepFrac <= 0.0f ||
                               all_hits[i] >= kSpanKeepFrac * (float)(all_hits[i] + band_pass[i]);
          std::fprintf(dbg, "%d,%d,%u,%.2f,%u,%u,%u,%.3f,%.3f,%d,%d,%d\n", (int)(i % gw), gh - 1 - (int)(i / gw), all_hits[i], hw[i],
                       band_pass[i], band_near.empty() ? 0u : band_near[i], near_hits[i], hz_min[i], hz_max[i], (int)grid[i],
                       (int)cand, (int)(cand && pass_ok));
        }
        std::fclose(dbg);
      }
      size_t n_rim = 0;
      for (size_t i = 0; i < N; ++i) {
        if (all_hits[i] < kSpanMinHits || all_scans[i] < kSpanMinScans) continue;
        if (hz_max[i] - hz_min[i] > kSpanMaxDz) continue;
        if (t_last[i] - t_first[i] < kSpanMinSeconds) { ++n_transient; continue; }
        const bool pass_ok = band_pass.empty() || kSpanKeepFrac <= 0.0f ||
                             all_hits[i] >= kSpanKeepFrac * (float)(all_hits[i] + band_pass[i]);
        if (!pass_ok) { ++n_passed; continue; }
        if (kSpanPeak > 0.0f && all_hits[i] < kSpanPeak * hits_max5[i]) { ++n_rim; continue; }
        feature_keep[i] = 1; ++n_flag;
        if (grid[i] != 100) { grid[i] = 100; ++n_kept; }
      }
      if (kSpanPeak > 0.0f)
        add_metric("grid height-span keep rim test (WC_SPAN_PEAK): %zu candidate cells with < %.2f of the hits of the densest cell within 5 cm not kept",
                   n_rim, kSpanPeak);
      printf("[grid] height-span keep: %zu cells restored (%zu flagged, %zu transient skipped, %zu passed through at their height, %zu rim)\n", n_kept, n_flag, n_transient, n_passed, n_rim);
      add_metric("grid height-span keep: %zu cells (%.2f m2) restored, %zu flagged, %zu transient skipped (>= %d hits, >= %d scans, z span <= %.2f m, seen over >= %.0f s; exempt from CC filter); hit share of rays at the object's height >= %.2f (WC_SPAN_KEEP_FRAC): %zu dropped",
                 n_kept, n_kept * (double)kRes * kRes, n_flag, n_transient, kSpanMinHits, kSpanMinScans, kSpanMaxDz, kSpanMinSeconds, kSpanKeepFrac, n_passed);
    }
  }
  {
    const double tot = std::max<size_t>(1, n_free_outside + n_free_upd + n_free_protected + n_free_vetoed);
    add_metric("grid free space: %s%s  (sensor z=%.2f m)  ray cells skipped: outside band %.1f%%, height veto %.2f%% (min w %.1f, margin %.2f m, range %s)",
               kHeightAwareFree ? "height layers" : "2D", kHeightVeto ? " + height veto" : "", kSensorZ,
               100.0 * n_free_outside / tot, 100.0 * n_free_vetoed / tot, kVetoMinW, kVetoMargin,
               kVetoPercentile ? "hit z p10-p90" : "hit z min-max");
  }
  printf("[grid] %d × %d cells  (%.1f × %.1f m)  log-odds raytrace"
         "  wall=[%.2f,%.2f m]  occ+=%.2f·w(r)  free-=%.2f  w ref=%.1f m\n",
         gw, gh, gw*kRes, gh*kRes, kWallZlo, kWallZhi, kLogOccHit, kLogFreeMiss, kHitRangeRef);
  add_metric("grid mode: range-weighted raytrace  occ+=%.2f*w(r) w=min(1,(%.1fm/r)^2)  free-=%.2f  clamp=%.1f  wall z=[%.2f,%.2f]  mean hit w=%.2f",
             kLogOccHit, kHitRangeRef, kLogFreeMiss, kLogClamp, kWallZlo, kWallZhi,
             n_hits ? sum_w / n_hits : 0.0);
  add_metric("  own-scan hit protection: %.2f%% of free updates skipped (%zu of %zu)",
             100.0 * n_free_protected / std::max<size_t>(1, n_free_protected + n_free_upd),
             n_free_protected, n_free_protected + n_free_upd);

  // ── 3. Morph close then erode: merge double walls, then thin back down ───
  {
    cv::Mat occ_mask(gh, gw, CV_8U, cv::Scalar(0));
    for (int r = 0; r < gh; ++r)
      for (int c = 0; c < gw; ++c)
        if (grid[r*gw+c] == 100) occ_mask.at<uint8_t>(r,c) = 255;

    cv::Mat k3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3,3));
    cv::morphologyEx(occ_mask, occ_mask, cv::MORPH_CLOSE, k3);  // bridge small gaps

    for (int r = 0; r < gh; ++r)
      for (int c = 0; c < gw; ++c) {
        if (occ_mask.at<uint8_t>(r,c) > 0) grid[r*gw+c] = 100;
        else if (grid[r*gw+c] == 100)       grid[r*gw+c] = -1;  // erased by thinning → unknown
      }
  }

  // ── 4. Connected component filter — remove small isolated occupied blobs ─
  // Walls form large connected shapes; noise/furniture hits are small clusters.
  {
    cv::Mat occ_mask(gh, gw, CV_8U, cv::Scalar(0));
    for (int r = 0; r < gh; ++r)
      for (int c = 0; c < gw; ++c)
        if (grid[r*gw+c] == 100) occ_mask.at<uint8_t>(r,c) = 255;

    cv::Mat labels, stats, centroids;
    int n_labels = cv::connectedComponentsWithStats(occ_mask, labels, stats, centroids);

    constexpr int kMinComponentCells = 75;

    // Semantic furniture exemption, with the persistence test the near / height-span
    // keeps use: a small blob holding furniture-labelled cells keeps the exemption
    // only if its cells were hit over >= furn_persist_s (median per-cell first-to-last
    // hit time).  Furniture is seen again on later passes; a moving object the
    // segmentation calls furniture is not (BK_01: a person in a manual wheelchair
    // crossing the hallway — the person is dropped as dynamic, the wheelchair reads as
    // a chair).  Env WC_SEM_FURN_PERSIST=<s>, 0 disables.
    double furn_persist_s = kSpanMinSeconds;
    if (const char *e = std::getenv("WC_SEM_FURN_PERSIST")) furn_persist_s = std::atof(e);
    std::vector<uint8_t> comp_transient(n_labels, 0);
    if (!sem_protect.empty() && !t_first.empty()) {
      std::vector<std::vector<double>> spans(n_labels);
      std::vector<uint8_t> has_furn(n_labels, 0);
      std::vector<double> c_first(n_labels, 1e18), c_last(n_labels, -1e18);
      double t0 = 1e18;
      for (size_t i = 0; i < t_first.size(); ++i) t0 = std::min(t0, t_first[i]);
      for (int r = 0; r < gh; ++r)
        for (int c = 0; c < gw; ++c) {
          const int lbl = labels.at<int>(r, c);
          if (lbl == 0 || stats.at<int>(lbl, cv::CC_STAT_AREA) >= kMinComponentCells) continue;
          const size_t i = (size_t)r * gw + c;
          if (sem_protect[i]) has_furn[lbl] = 1;
          if (t_last[i] < t_first[i]) continue;   // no wall-band hits (morph-close cell)
          spans[lbl].push_back(t_last[i] - t_first[i]);
          c_first[lbl] = std::min(c_first[lbl], t_first[i]);
          c_last[lbl]  = std::max(c_last[lbl], t_last[i]);
        }
      size_t n_blob = 0, n_rm = 0, cells_rm = 0;
      for (int lbl = 1; lbl < n_labels; ++lbl) {
        if (!has_furn[lbl]) continue;
        ++n_blob;
        auto &s = spans[lbl];
        double med = 0.0;
        if (!s.empty()) { std::nth_element(s.begin(), s.begin() + s.size() / 2, s.end()); med = s[s.size() / 2]; }
        const bool transient = furn_persist_s > 0 && med < furn_persist_s;
        comp_transient[lbl] = transient;
        if (transient) { ++n_rm; cells_rm += stats.at<int>(lbl, cv::CC_STAT_AREA); }
        const double mx = (centroids.at<double>(lbl, 0) + 0.5) * kRes + xmin;   // map (yaml) frame
        const double my = (centroids.at<double>(lbl, 1) + 0.5) * kRes + ymin;
        printf("[sem] small furniture blob %3d cells at (%6.2f, %6.2f): median cell hit span %5.1f s, seen %6.1f-%6.1f s -> %s\n",
               stats.at<int>(lbl, cv::CC_STAT_AREA), mx, my, med,
               s.empty() ? 0.0 : c_first[lbl] - t0, s.empty() ? 0.0 : c_last[lbl] - t0, transient ? "removed (transient)" : "kept");
      }
      add_metric("semantic furniture persistence (WC_SEM_FURN_PERSIST=%.0f s): %zu small furniture blobs, %zu removed as transient (%zu cells, %.2f m2)",
                 furn_persist_s, n_blob, n_rm, cells_rm, cells_rm * (double)kRes * kRes);
    }
    for (int r = 0; r < gh; ++r)
      for (int c = 0; c < gw; ++c) {
        int lbl = labels.at<int>(r, c);
        if (lbl == 0) continue;  // background
        if (stats.at<int>(lbl, cv::CC_STAT_AREA) < kMinComponentCells && !feature_keep[r * gw + c] &&
            (sem_protect.empty() || !sem_protect[r * gw + c] || comp_transient[lbl]))
          grid[r * gw + c] = -1;  // remove small blob → unknown (height-span features, persistent semantic furniture exempt)
      }
    printf("[grid] CC filter: removed blobs < %d cells  (%d components total)\n",
           kMinComponentCells, n_labels - 1);
  }

  // ── 6. Free space: ray-observed + chair path + small enclosed holes ─────
  // The old BFS flooded from the sensor origins through every non-occupied
  // cell, unknown included, so one gap in an outer wall flooded the whole grid
  // rectangle.  Now free space is only:
  //   - cells the raytrace observed as free (already 0),
  //   - the cells the chair drove through,
  //   - unknown pockets that are enclosed (don't touch the grid border) and
  //     small (≤ kMaxHoleM2) — behind furniture, under tables.  Larger unseen
  //     areas (e.g. a closet never looked into) stay unknown.
  // Outside the building stays unknown regardless of wall gaps.
  {
    constexpr double kMaxHoleM2 = 1.0;

    for (const auto &[nid, o] : per_scan_origin_) {
      int ocx, ocy;
      to_cell(o.x, o.y, ocx, ocy);
      if (ocx < 0 || ocx >= gw || ocy < 0 || ocy >= gh) continue;
      int8_t &v = grid[ocy * gw + ocx];
      if (v != 100) v = 0;
    }

    cv::Mat unk(gh, gw, CV_8U, cv::Scalar(0));
    for (int i = 0; i < gw * gh; ++i)
      if (grid[i] == -1) unk.data[i] = 255;
    cv::Mat labels, stats, centroids;
    const int n_lab = cv::connectedComponentsWithStats(unk, labels, stats, centroids, 4);

    const int max_hole_cells = (int)(kMaxHoleM2 / ((double)kRes * kRes));
    std::vector<uint8_t> fill(n_lab, 0);
    int n_holes = 0, n_big_enclosed = 0;
    size_t n_hole_cells = 0;
    for (int l = 1; l < n_lab; ++l) {
      const int x = stats.at<int>(l, cv::CC_STAT_LEFT),  y = stats.at<int>(l, cv::CC_STAT_TOP);
      const int w = stats.at<int>(l, cv::CC_STAT_WIDTH), h = stats.at<int>(l, cv::CC_STAT_HEIGHT);
      const int area = stats.at<int>(l, cv::CC_STAT_AREA);
      const bool touches_border = x == 0 || y == 0 || x + w == gw || y + h == gh;
      if (touches_border) continue;
      if (area > max_hole_cells) { ++n_big_enclosed; continue; }
      fill[l] = 1;
      ++n_holes;
      n_hole_cells += area;
    }
    for (int r = 0; r < gh; ++r)
      for (int c = 0; c < gw; ++c)
        if (fill[labels.at<int>(r, c)]) grid[r * gw + c] = 0;

    printf("[grid] free space: filled %d enclosed unknown holes (%zu cells), kept %d larger enclosed areas unknown\n",
           n_holes, n_hole_cells, n_big_enclosed);
    add_metric("free space: ray-observed + path + %d enclosed holes filled (%.2f m2, each <= %.1f m2); %d larger enclosed unknown areas kept",
               n_holes, n_hole_cells * (double)kRes * kRes, kMaxHoleM2, n_big_enclosed);
  }
  // Where the final occupied cells' evidence came from: nearest hit range.
  {
    size_t n_near = 0, n_mid = 0, n_far = 0, n_nohit = 0;
    for (int i = 0; i < gw * gh; ++i) {
      if (grid[i] != 100) continue;
      const float r = min_hit_r[i];
      if      (r > 1e8f) ++n_nohit;  // added by morph close
      else if (r < 1.3f) ++n_near;
      else if (r < 1.9f) ++n_mid;
      else               ++n_far;
    }
    const double tot = std::max<size_t>(1, n_near + n_mid + n_far + n_nohit);
    add_metric("grid occupied by nearest hit range: <1.3m %.1f%%  1.3-1.9m %.1f%%  >1.9m %.1f%%  morph-only %.1f%%",
               100.0 * n_near / tot, 100.0 * n_mid / tot, 100.0 * n_far / tot, 100.0 * n_nohit / tot);
  }

  // ── 6b. Semantic furniture fill (WC_SEM_FURNITURE=fill) ─────────────────
  if (sem_furn_mode == 2) {
    constexpr int   kSemCloseCells = 9;      // 22.5 cm
    constexpr float kSemPathClear  = 0.30f;  // m around each graph node (chair half-width)
    cv::Mat furn(gh, gw, CV_8U, cv::Scalar(0)), path_mask(gh, gw, CV_8U, cv::Scalar(0));
    for (int i = 0; i < gw * gh; ++i)
      if (sem_cell[i] == kSemFurniture && grid[i] == 100) furn.data[i] = 1;
    cv::Mat closed;
    cv::morphologyEx(furn, closed, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(kSemCloseCells, kSemCloseCells)));
    const int pr = (int)std::ceil(kSemPathClear / kRes);
    for (const auto &[id, T] : viz_poses_) {
      if (id <= 0) continue;
      int cx, cy;
      to_cell(T.x(), T.y(), cx, cy);
      cv::circle(path_mask, cv::Point(cx, cy), pr, cv::Scalar(1), -1);
    }
    size_t n_fill = 0, n_from_free = 0, n_path = 0;
    for (int i = 0; i < gw * gh; ++i) {
      if (!closed.data[i] || furn.data[i] || grid[i] == 100) continue;
      if (path_mask.data[i]) { ++n_path; continue; }
      if (grid[i] == 0) ++n_from_free;
      grid[i] = 100;
      sem_filled[i] = 1;
      sem_protect[i] = 1;
      ++n_fill;
    }
    printf("[sem] furniture fill: %zu cells (%.2f m2) occupied (%zu were free), %zu skipped on the chair path\n",
           n_fill, n_fill * (double)kRes * kRes, n_from_free, n_path);
    add_metric("semantic furniture fill: close %.1f cm  %zu cells (%.2f m2) set occupied (%zu were ray-free), %zu skipped within %.2f m of the path",
               kSemCloseCells * kRes * 100, n_fill, n_fill * (double)kRes * kRes, n_from_free, n_path, kSemPathClear);
  }
  if (semantic_) {
    size_t n_furn = 0, n_prot = 0;
    for (int i = 0; i < gw * gh; ++i) {
      if (grid[i] != 100) continue;
      if (sem_cell[i] == kSemFurniture) ++n_furn;
      if (sem_protect[i]) ++n_prot;
    }
    add_metric("semantic furniture mode: %s (WC_SEM_FURNITURE=fill|protect|off)  occupied furniture cells %zu (%.2f m2), kept by the CC filter / fill %zu",
               sem_furn_mode == 2 ? "fill" : sem_furn_mode == 1 ? "protect" : "off",
               n_furn, n_furn * (double)kRes * kRes, n_prot);
  }

  // ── 7. Wall thinning (env WC_THIN_WALLS=1) ──────────────────────────────
  // Wall-like occupied cells are reduced to a centre line (Zhang–Suen), spurs
  // shorter than kThinPrune cells are trimmed, and the line is redrawn
  // kThinWidth cells wide (7.5 cm).  Untouched:
  //   - height-span feature cells (feature_keep), dilated by 1 cell;
  //   - furniture: cells >= kThinBlobDt from the edge, in compact cores of
  //     >= kThinMinSeed cells (a core >= kThinElong:1 and >= kThinMinWallLen
  //     long is a thick wall and IS thinned), grown back over the footprint;
  //   - ledge walls, found automatically: most outer walls carry a ~0.75 m
  //     ledge 12–15 cm deep, and for the chair its front is the obstacle edge,
  //     so those walls stay thick.  Seeds = occupied cells within
  //     kLedgeNearUnk of unknown space (outer walls) whose hits all sit high
  //     (hit-height p10 >= kLedgeZmin, weight >= 2) — the ledge front.  Seed
  //     runs shorter than kLedgeMinLen (after bridging 2-cell gaps) are
  //     dropped; protected = occupied cells within kLedgeNearUnk of unknown
  //     and kLedgeGrow of a seed.  On 10-12-01 this finds all 14 squares the
  //     user marked except one short wall (F2), plus the ledge continuing
  //     along the bottom wall (D6, F6–H6) and in H1/J2.
  //     Optional extra squares: WC_LEDGE_SQUARES="B2 K3" (50-cell squares of
  //     the saved PGM, columns A.. left to right, rows 1.. top to bottom).
  // Removed cells become free if nearer free than unknown space, else unknown;
  // removed cells that would let free space touch unknown space are put back.
  // Validated in Python (analysis/thin_walls.py --auto-ledge) on 10-12-01:
  // walls 11.5 -> 7.5 cm median, no new openings, features and furniture kept.
  // On by default; WC_THIN_WALLS=0 disables.
  // Runs in PGM orientation (row 0 = max y) so it matches the Python exactly.
  {
    const char *tw_env = std::getenv("WC_THIN_WALLS");
    const bool kThinWalls = !(tw_env && std::atoi(tw_env) == 0);
    if (kThinWalls) {
      constexpr float kThinBlobDt     = 3.5f;   // cells (core >= ~17.5 cm thick)
      constexpr int   kThinMinSeed    = 12;     // cells
      constexpr float kThinElong      = 4.0f;
      constexpr float kThinMinWallLen = 20.0f;  // cells (50 cm)
      constexpr int   kThinPrune      = 5;      // cells (12.5 cm spurs)
      int   kThinWidth      = 3;      // cells (7.5 cm); WC_THIN_WIDTH overrides (odd; diagnostic)
      if (const char *e = std::getenv("WC_THIN_WIDTH")) kThinWidth = std::max(1, std::atoi(e) | 1);
      constexpr float kThinLedgeBand  = 8.0f;   // cells (20 cm)
      constexpr int   kThinSquare     = 50;     // cells per labelled square
      constexpr float kLedgeZmin      = 0.50f;  // m, hit-height p10 of a ledge-front cell
      constexpr float kLedgeNearUnk   = 10.0f;  // cells (25 cm) from unknown space
      constexpr float kLedgeMinLen    = 20.0f;  // cells (50 cm) of seed run
      constexpr int   kLedgeGrow      = 6;      // cells (15 cm) from a seed
      const int H = gh, W = gw;
      auto at = [&](int ir, int c) -> int8_t & { return grid[(size_t)(H - 1 - ir) * W + c]; };
      cv::Mat occ(H, W, CV_8U, cv::Scalar(0)), fre(H, W, CV_8U, cv::Scalar(0)), unk(H, W, CV_8U, cv::Scalar(0));
      cv::Mat feat(H, W, CV_8U, cv::Scalar(0));
      for (int ir = 0; ir < H; ++ir)
        for (int c = 0; c < W; ++c) {
          const int8_t v = at(ir, c);
          if (v == 100) occ.at<uint8_t>(ir, c) = 1;
          else if (v == 0) fre.at<uint8_t>(ir, c) = 1;
          else unk.at<uint8_t>(ir, c) = 1;
          if (feature_keep[(size_t)(H - 1 - ir) * W + c]) feat.at<uint8_t>(ir, c) = 1;
        }
      const cv::Mat k3 = cv::Mat::ones(3, 3, CV_8U);
      // distance (cells) to the nearest cell of a class
      auto dist_to = [&](const cv::Mat &cls) {
        cv::Mat src = (cls == 0) / 255, d;   // 1 where not the class, 0 on the class
        cv::distanceTransform(src, d, cv::DIST_L2, 5);
        return d;
      };
      // protected: features
      cv::Mat prot;
      cv::dilate(feat, prot, k3);
      prot = prot & occ;
      // protected: compact thick cores (furniture)
      cv::Mat dt_occ;
      cv::distanceTransform(occ, dt_occ, cv::DIST_L2, 5);
      cv::Mat seed = (dt_occ >= kThinBlobDt) / 255;
      cv::Mat lab, st, cen;
      const int n_lab = cv::connectedComponentsWithStats(seed, lab, st, cen, 8);
      std::vector<std::vector<cv::Point2f>> comp_pts(n_lab);
      for (int ir = 0; ir < H; ++ir)
        for (int c = 0; c < W; ++c) {
          const int l = lab.at<int>(ir, c);
          if (l > 0) comp_pts[l].emplace_back((float)c, (float)ir);
        }
      const cv::Mat d_unk = dist_to(unk), d_free = dist_to(fre);
      // Semantic core decisions (labels loaded):
      //  - furniture override (WC_SEM_FURNITURE protect/fill): an elongated
      //    thick core that is mostly furniture-labelled (bench, desk run,
      //    sofa) is kept, not thinned like a thick wall;
      //  - wall override (WC_SEM_WALLS, default on): a short (< kThinMinWallLen)
      //    but elongated (>= kThinElong:1) core that is mostly structure-
      //    labelled is a wall stretch, thinned like one.  KP_02 dev_3: a
      //    double wall (two visits 5 cm apart) on the interior hallway wall
      //    left a 15x2-cell core, kept as "furniture" and 22 cm thick.
      //    Only away from unknown space (> kLedgeNearUnk): outer walls carry
      //    the ledges, which the RealSenses barely see (3% of ledge points
      //    labelled on KP_02), so a missed ledge there keeps today's rule.
      //    Compact structure cores (pillars, ~1:1) are never thinned.
      bool sem_walls = semantic_;
      if (const char *e = std::getenv("WC_SEM_WALLS")) sem_walls = sem_walls && std::atoi(e) != 0;
      cv::Mat keep_seed(H, W, CV_8U, cv::Scalar(0));
      int n_furn = 0, n_thick_wall = 0, n_sem_kept = 0, n_sem_wall = 0, n_sem_wall_outer = 0;
      for (int l = 1; l < n_lab; ++l) {
        if (st.at<int>(l, cv::CC_STAT_AREA) < kThinMinSeed) continue;
        const cv::RotatedRect rr = cv::minAreaRect(comp_pts[l]);
        const float lng = std::max(rr.size.width, rr.size.height) + 1.0f;
        const float sht = std::min(rr.size.width, rr.size.height) + 1.0f;
        const bool elongated = lng >= kThinElong * sht;
        size_t nf = 0, ns = 0;
        bool near_unknown = false;
        for (const auto &p : comp_pts[l]) {
          if (d_unk.at<float>((int)p.y, (int)p.x) <= kLedgeNearUnk) near_unknown = true;
          if (sem_cell.empty()) continue;
          const uint8_t g = sem_cell[(size_t)(H - 1 - (int)p.y) * W + (int)p.x];
          if (g == kSemFurniture) ++nf;
          else if (g == kSemStructure || g == kSemDoor || g == kSemGlass) ++ns;
        }
        const size_t sz = comp_pts[l].size();
        if (elongated && lng >= kThinMinWallLen) {
          if (!(sem_furn_mode >= 1 && nf > 2 * ns && nf >= 0.3 * sz)) { ++n_thick_wall; continue; }
          ++n_sem_kept;
        } else if (sem_walls && elongated && ns > 2 * nf && ns >= 0.3 * sz) {
          if (!near_unknown) { ++n_sem_wall; ++n_thick_wall; continue; }
          ++n_sem_wall_outer;
        }
        ++n_furn;
        for (const auto &p : comp_pts[l]) keep_seed.at<uint8_t>((int)p.y, (int)p.x) = 1;
      }
      cv::Mat blob;
      cv::dilate(keep_seed, blob, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9)));
      blob = blob & occ;
      // protected: ledge walls in the listed squares
      cv::Mat ledge(H, W, CV_8U, cv::Scalar(0)), ledge_near(H, W, CV_8U, cv::Scalar(0));
      int n_ledge_seed = 0, n_ledge_runs = 0;
      if (!cell_zlo.empty() && !cell_hw.empty()) {
        cv::Mat lseed(H, W, CV_8U, cv::Scalar(0));
        for (int ir = 0; ir < H; ++ir)
          for (int c = 0; c < W; ++c) {
            const size_t gi = (size_t)(H - 1 - ir) * W + c;
            if (occ.at<uint8_t>(ir, c) && cell_hw[gi] >= 2.0f && cell_zlo[gi] >= kLedgeZmin &&
                d_unk.at<float>(ir, c) <= kLedgeNearUnk)
              lseed.at<uint8_t>(ir, c) = 1;
          }
        cv::Mat joined, llab, lst, lcen;
        cv::dilate(lseed, joined, cv::Mat::ones(5, 5, CV_8U));
        const int nl = cv::connectedComponentsWithStats(joined, llab, lst, lcen, 8);
        std::vector<std::vector<cv::Point2f>> lpts(nl);
        for (int ir = 0; ir < H; ++ir)
          for (int c = 0; c < W; ++c) {
            const int l = llab.at<int>(ir, c);
            if (l > 0) lpts[l].emplace_back((float)c, (float)ir);
          }
        std::vector<uint8_t> lkeep(nl, 0);
        for (int l = 1; l < nl; ++l) {
          const cv::RotatedRect rr = cv::minAreaRect(lpts[l]);
          if (std::max(rr.size.width, rr.size.height) >= kLedgeMinLen) { lkeep[l] = 1; ++n_ledge_runs; }
        }
        for (int ir = 0; ir < H; ++ir)
          for (int c = 0; c < W; ++c)
            if (lseed.at<uint8_t>(ir, c) && !lkeep[llab.at<int>(ir, c)]) lseed.at<uint8_t>(ir, c) = 0;
        n_ledge_seed = cv::countNonZero(lseed);
        cv::Mat near;
        cv::dilate(lseed, near, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * kLedgeGrow + 1, 2 * kLedgeGrow + 1)));
        for (int ir = 0; ir < H; ++ir)
          for (int c = 0; c < W; ++c)
            if (near.at<uint8_t>(ir, c) && occ.at<uint8_t>(ir, c) && d_unk.at<float>(ir, c) <= kLedgeNearUnk)
              ledge.at<uint8_t>(ir, c) = 1;
        ledge_near = near;
      }
      // Ledge fill (env WC_LEDGE_FILL, default on): free cells enclosed between
      // the ledge front and the wall become occupied.  The cells under a ledge
      // also catch the wall face's scatter, so their hits span ~0.2–0.7 m and the
      // height veto lets low rays to the wall foot clear them; where the chair
      // drove close, more low rays pass and the band breaks (KP_02 right room,
      // GT poses: break cells cleared by 6790 rays vs 3166 for kept ones, net
      // log-odds −246 vs +8).  For the chair the ledge front is the edge.
      // Only inside the ledge zone (near a seed, within kLedgeNearUnk of
      // unknown), only gaps a 7-cell (17.5 cm) close bridges.
      bool ledge_fill_on = true;
      if (const char *e = std::getenv("WC_LEDGE_FILL")) ledge_fill_on = std::atoi(e) != 0;
      cv::Mat ledge_fill(H, W, CV_8U, cv::Scalar(0));
      if (ledge_fill_on && cv::countNonZero(ledge) > 0) {
        cv::Mat closed;
        cv::morphologyEx(ledge, closed, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));
        for (int ir = 0; ir < H; ++ir)
          for (int c = 0; c < W; ++c)
            if (closed.at<uint8_t>(ir, c) && fre.at<uint8_t>(ir, c) && ledge_near.at<uint8_t>(ir, c) &&
                d_unk.at<float>(ir, c) <= kLedgeNearUnk)
              ledge_fill.at<uint8_t>(ir, c) = 1;
      }
      add_metric("grid ledge fill (WC_LEDGE_FILL): %s, %d free cells (%.2f m2) between ledge front and wall set occupied",
                 ledge_fill_on ? "on" : "off", cv::countNonZero(ledge_fill), cv::countNonZero(ledge_fill) * (double)kRes * kRes);
      std::string ledge_list;
      if (const char *e = std::getenv("WC_LEDGE_SQUARES")) {
        std::istringstream ss(e);
        std::string sq;
        while (ss >> sq) {
          if (sq.size() < 2 || !std::isalpha((unsigned char)sq[0])) continue;
          const int cs = std::toupper((unsigned char)sq[0]) - 'A', rs = std::atoi(sq.c_str() + 1) - 1;
          if (rs < 0) continue;
          for (int ir = rs * kThinSquare; ir < std::min(H, (rs + 1) * kThinSquare); ++ir)
            for (int c = cs * kThinSquare; c < std::min(W, (cs + 1) * kThinSquare); ++c)
              if (occ.at<uint8_t>(ir, c) && d_unk.at<float>(ir, c) <= kThinLedgeBand) ledge.at<uint8_t>(ir, c) = 1;
          ledge_list += (ledge_list.empty() ? "" : " ") + sq;
        }
      }
      // Semantic: only the furniture gap fill is protected here.  Protecting
      // every furniture-labelled cell (first try, KP_02 dev_2) kept thin
      // partitions and wall stretches the network calls furniture 15–20 cm
      // thick; elongated furniture cores are handled in the core test above.
      cv::Mat semp(H, W, CV_8U, cv::Scalar(0));
      if (!sem_filled.empty())
        for (int ir = 0; ir < H; ++ir)
          for (int c = 0; c < W; ++c)
            if (sem_filled[(size_t)(H - 1 - ir) * W + c]) semp.at<uint8_t>(ir, c) = 1;
      semp = semp & occ;
      cv::Mat protect = prot | blob | ledge | semp;
      cv::Mat wall = occ & (1 - protect);

      // Zhang–Suen thinning (as cv::ximgproc::thinning, THINNING_ZHANGSUEN)
      cv::Mat sk = wall.clone();
      for (bool changed = true; changed;) {
        changed = false;
        for (int iter = 0; iter < 2; ++iter) {
          cv::Mat marker(H, W, CV_8U, cv::Scalar(0));
          for (int i = 1; i < H - 1; ++i)
            for (int j = 1; j < W - 1; ++j) {
              if (!sk.at<uint8_t>(i, j)) continue;
              const int p2 = sk.at<uint8_t>(i - 1, j), p3 = sk.at<uint8_t>(i - 1, j + 1);
              const int p4 = sk.at<uint8_t>(i, j + 1), p5 = sk.at<uint8_t>(i + 1, j + 1);
              const int p6 = sk.at<uint8_t>(i + 1, j), p7 = sk.at<uint8_t>(i + 1, j - 1);
              const int p8 = sk.at<uint8_t>(i, j - 1), p9 = sk.at<uint8_t>(i - 1, j - 1);
              const int A = (p2 == 0 && p3 == 1) + (p3 == 0 && p4 == 1) + (p4 == 0 && p5 == 1) + (p5 == 0 && p6 == 1) +
                            (p6 == 0 && p7 == 1) + (p7 == 0 && p8 == 1) + (p8 == 0 && p9 == 1) + (p9 == 0 && p2 == 1);
              const int B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
              const int m1 = iter == 0 ? p2 * p4 * p6 : p2 * p4 * p8;
              const int m2 = iter == 0 ? p4 * p6 * p8 : p2 * p6 * p8;
              if (A == 1 && B >= 2 && B <= 6 && m1 == 0 && m2 == 0) marker.at<uint8_t>(i, j) = 1;
            }
          if (cv::countNonZero(marker)) { sk = sk & (1 - marker); changed = true; }
        }
      }
      // spur pruning: peel endpoints kThinPrune times, regrow along the skeleton
      auto endpoints = [&](const cv::Mat &s) {
        cv::Mat n;
        cv::filter2D(s, n, CV_32F, cv::Mat::ones(3, 3, CV_32F), cv::Point(-1, -1), 0, cv::BORDER_CONSTANT);
        cv::Mat sf; s.convertTo(sf, CV_32F);
        return (s > 0) & ((n - sf) == 1.0f);     // 255 where endpoint
      };
      cv::Mat s = sk.clone();
      for (int k = 0; k < kThinPrune; ++k) s = s & (1 - endpoints(s) / 255);
      cv::Mat grow = s.clone();
      for (int k = 0; k < kThinPrune; ++k) {
        cv::Mat ep = endpoints(grow) / 255, epd;
        cv::dilate(ep, epd, k3);
        grow = grow | (epd & sk);
      }
      cv::Mat new_wall;
      cv::dilate(grow, new_wall, cv::Mat::ones(kThinWidth, kThinWidth, CV_8U));
      // Side-aware redraw (env WC_THIN_SIDE=1, opt-in; 2026-11-18).  The centre
      // line of a wall seen from one side only sits at its surface, so the
      // centred kThinWidth redraw puts ~1 cell in front of it: ~4 cm of passage
      // width on KP_02 (tape-checked, WC_THIN_WIDTH=1 run dev_55).  Rays only
      // hit wall surfaces, so a wall seen from both rooms is two face bands with
      // unknown space between them.  Marching from a line cell away from its
      // nearest free cell, across its own band of occupied cells: if the first
      // cell past the band is unknown, the line is one face (one-sided) and its
      // redraw keeps only cells no closer to free space than the line itself, so
      // the wall is drawn from the surface backwards.  If it is free (a thin
      // partition, or faces merged into one band), or the band is thicker than
      // kSideReach, and within kSideEnd cells of a line end (door jambs), the
      // full centred redraw stays, as it does for line pieces shorter than
      // kSideMinLine.  (First version looked for free space up to
      // 20 cm behind: it found the room across interior walls, KP_02 dev_56.)
      // WC_THIN_SIDE=2 also draws every other line cell (bands with free space
      // on both sides, thick bands) 1 cell wide, keeping only line ends full.
      // KP_02 dev_58 edge check: most passage edges are two-sided bands; the
      // 1-cell line matches the single-scan widths there (median +0.2 cm over 5
      // passages, tape #8 +3) while a 1-cell line END retreats (#6 +20 cm).
      int thin_side = 0;
      if (const char *e = std::getenv("WC_THIN_SIDE")) thin_side = std::atoi(e);
      int n_side_line = 0, n_line = 0, n_side_fewer = 0;
      if (thin_side) {
        constexpr int   kSideReach = 8;   // cells (20 cm): thicker bands are left as they are
        constexpr int   kSideEnd   = 2;   // cells from a line end kept at full width
        cv::Mat nf_src = (fre == 0) / 255, nf_d, nf_lab;
        cv::distanceTransform(nf_src, nf_d, nf_lab, cv::DIST_L2, 5, cv::DIST_LABEL_PIXEL);
        int max_lab = 0;
        for (int ir = 0; ir < H; ++ir)
          for (int c = 0; c < W; ++c)
            if (fre.at<uint8_t>(ir, c)) max_lab = std::max(max_lab, nf_lab.at<int>(ir, c));
        std::vector<cv::Point> lab_pt(max_lab + 1, cv::Point(-1, -1));
        for (int ir = 0; ir < H; ++ir)
          for (int c = 0; c < W; ++c)
            if (fre.at<uint8_t>(ir, c)) lab_pt[nf_lab.at<int>(ir, c)] = cv::Point(c, ir);
        // line ends: neighbours form one connected run (crossing number 1) and
        // there are at most 3 of them, so a line that finishes in a hook or a
        // 2x2 clump counts too (BK_01 dev_9: a kitchen door jamb ending in a
        // hook was thinned and pulled back, doorway +7 cm).
        cv::Mat ends(H, W, CV_8U, cv::Scalar(0));
        for (int i = 1; i < H - 1; ++i)
          for (int j = 1; j < W - 1; ++j) {
            if (!grow.at<uint8_t>(i, j)) continue;
            const int q[8] = {grow.at<uint8_t>(i - 1, j), grow.at<uint8_t>(i - 1, j + 1), grow.at<uint8_t>(i, j + 1),
                              grow.at<uint8_t>(i + 1, j + 1), grow.at<uint8_t>(i + 1, j), grow.at<uint8_t>(i + 1, j - 1),
                              grow.at<uint8_t>(i, j - 1), grow.at<uint8_t>(i - 1, j - 1)};
            int A = 0, B = 0;
            for (int k = 0; k < 8; ++k) { B += q[k] != 0; A += (q[k] == 0 && q[(k + 1) % 8] != 0); }
            if (B <= 1 || (A == 1 && B <= 3)) ends.at<uint8_t>(i, j) = 1;
          }
        cv::Mat near_end;
        cv::dilate(ends, near_end, cv::Mat::ones(2 * kSideEnd + 1, 2 * kSideEnd + 1, CV_8U));
        // short separate line pieces (< kSideMinLine cells) keep the full redraw:
        // drawn 1 cell wide they fall under the speck pass (R03_03 dev_18 lost a
        // ~40 cm thin line, likely a door edge-on; BK_01 dev_9 small blobs).
        constexpr int kSideMinLine = 24;   // cells (60 cm of line)
        {
          cv::Mat cl, cst, ccen;
          const int nc = cv::connectedComponentsWithStats(grow, cl, cst, ccen, 8);
          for (int ir = 0; ir < H; ++ir)
            for (int c = 0; c < W; ++c) {
              const int k = cl.at<int>(ir, c);
              if (k > 0 && k < nc && cst.at<int>(k, cv::CC_STAT_AREA) < kSideMinLine) near_end.at<uint8_t>(ir, c) = 1;
            }
        }
        const int hw = kThinWidth / 2;
        cv::Mat side_wall(H, W, CV_8U, cv::Scalar(0));
        cv::Mat line_cls(H, W, CV_8U, cv::Scalar(0));   // debug: 1 one-sided, 2 free behind, 3 thick, 4 line end, 5 no free
        for (int ir = 0; ir < H; ++ir)
          for (int c = 0; c < W; ++c) {
            if (!grow.at<uint8_t>(ir, c)) continue;
            ++n_line;
            bool one_sided = false;
            uint8_t cls = 5;
            const int l = nf_lab.at<int>(ir, c);
            if (near_end.at<uint8_t>(ir, c)) cls = 4;
            else if (l >= 0 && l <= max_lab && lab_pt[l].x >= 0) {
              const float nx = (float)(c - lab_pt[l].x), ny = (float)(ir - lab_pt[l].y), nn = std::hypot(nx, ny);
              if (nn > 0.0f) {
                cls = 3;
                for (int k = 1; k <= kSideReach; ++k) {
                  const int cc = (int)std::lround(c + k * nx / nn), rr = (int)std::lround(ir + k * ny / nn);
                  if (cc < 0 || cc >= W || rr < 0 || rr >= H) break;
                  if (occ.at<uint8_t>(rr, cc)) continue;          // still inside the band
                  one_sided = unk.at<uint8_t>(rr, cc) != 0;       // first cell past it
                  cls = one_sided ? 1 : 2;
                  break;
                }
              }
            }
            line_cls.at<uint8_t>(ir, c) = cls;
            if (one_sided) ++n_side_line;
            const float ds = d_free.at<float>(ir, c);
            const bool line_only = thin_side >= 2 && !one_sided && cls != 4;
            for (int dr = -hw; dr <= hw; ++dr)
              for (int dc = -hw; dc <= hw; ++dc) {
                const int rr = ir + dr, cc = c + dc;
                if (rr < 0 || rr >= H || cc < 0 || cc >= W) continue;
                if (one_sided && d_free.at<float>(rr, cc) < ds - 0.3f) continue;
                if (line_only && (dr || dc)) continue;
                side_wall.at<uint8_t>(rr, cc) = 1;
              }
          }
        n_side_fewer = cv::countNonZero(new_wall & (wall | fre)) - cv::countNonZero(side_wall & (wall | fre));
        if (const char *dbg = std::getenv("WC_THIN_SIDE_DEBUG")) {
          // PGM orientation.  free white, unknown grey, protected green, other wall
          // cells light grey; line cells: one-sided red, free behind blue, thick
          // magenta, line end yellow, no free cyan.
          cv::Mat img(H, W, CV_8UC3, cv::Scalar(128, 128, 128));
          const cv::Vec3b col[6] = {{0, 0, 0}, {0, 0, 230}, {230, 80, 0}, {200, 0, 200}, {0, 220, 230}, {230, 230, 0}};
          for (int ir = 0; ir < H; ++ir)
            for (int c = 0; c < W; ++c) {
              cv::Vec3b &p = img.at<cv::Vec3b>(ir, c);
              if (fre.at<uint8_t>(ir, c)) p = {255, 255, 255};
              if (wall.at<uint8_t>(ir, c)) p = {200, 200, 200};
              if (protect.at<uint8_t>(ir, c)) p = {60, 170, 60};
              if (line_cls.at<uint8_t>(ir, c)) p = col[line_cls.at<uint8_t>(ir, c)];
            }
          cv::imwrite(dbg, img);
        }
        new_wall = side_wall;
      }
      new_wall = new_wall & (wall | fre);
      cv::Mat removed = wall & (1 - new_wall);

      // write back: removed -> free / unknown, new wall and protected -> occupied
      for (int ir = 0; ir < H; ++ir)
        for (int c = 0; c < W; ++c) {
          if (removed.at<uint8_t>(ir, c))
            at(ir, c) = d_free.at<float>(ir, c) <= d_unk.at<float>(ir, c) ? 0 : -1;
          if (new_wall.at<uint8_t>(ir, c) || protect.at<uint8_t>(ir, c) || ledge_fill.at<uint8_t>(ir, c)) at(ir, c) = 100;
        }
      // seal: no free/unknown contact that the input grid did not have
      auto contact = [&](bool from_grid, const cv::Mat &f0, const cv::Mat &u0) {
        cv::Mat f(H, W, CV_8U), u(H, W, CV_8U);
        for (int ir = 0; ir < H; ++ir)
          for (int c = 0; c < W; ++c) {
            const int8_t v = from_grid ? at(ir, c) : (f0.at<uint8_t>(ir, c) ? 0 : (u0.at<uint8_t>(ir, c) ? -1 : 100));
            f.at<uint8_t>(ir, c) = v == 0; u.at<uint8_t>(ir, c) = v == -1;
          }
        cv::Mat out(H, W, CV_8U, cv::Scalar(0));
        for (int ir = 0; ir < H; ++ir)
          for (int c = 0; c < W; ++c) {
            const bool fr = f.at<uint8_t>(ir, c), un = u.at<uint8_t>(ir, c);
            if (!fr && !un) continue;
            const cv::Mat &other = fr ? u : f;
            if ((ir > 0 && other.at<uint8_t>(ir - 1, c)) || (ir < H - 1 && other.at<uint8_t>(ir + 1, c)) ||
                (c > 0 && other.at<uint8_t>(ir, c - 1)) || (c < W - 1 && other.at<uint8_t>(ir, c + 1)))
              out.at<uint8_t>(ir, c) = 1;
          }
        return out;
      };
      const cv::Mat base = contact(false, fre, unk);
      size_t n_restored = 0;
      for (int it = 0; it < 20; ++it) {
        const cv::Mat now = contact(true, fre, unk);
        size_t n_it = 0;
        for (int ir = 0; ir < H; ++ir)
          for (int c = 0; c < W; ++c)
            if (now.at<uint8_t>(ir, c) && !base.at<uint8_t>(ir, c) && removed.at<uint8_t>(ir, c) && at(ir, c) != 100) {
              at(ir, c) = 100; ++n_it;
            }
        n_restored += n_it;
        if (n_it == 0) break;
      }
      const size_t n_removed = (size_t)cv::countNonZero(removed) - n_restored;
      printf("[grid] wall thinning: %zu cells removed (%zu put back by the seal); protected: features %d, furniture %d, ledge %d, semantic furniture %d cells\n",
             n_removed, n_restored, cv::countNonZero(prot), cv::countNonZero(blob), cv::countNonZero(ledge), cv::countNonZero(semp));
      add_metric("grid wall thinning (WC_THIN_WALLS=0 disables): %zu cells (%.2f m2) removed, %zu put back by the seal; walls redrawn %d cells wide; protected cells: features %d, furniture %d (%d compact cores, %d of them elongated but furniture-labelled; %d thick-wall cores thinned, %d of them short structure-labelled interior cores (WC_SEM_WALLS), %d such cores near unknown kept), ledge %d (auto: %d seed cells in %d runs; extra squares \"%s\"), semantic fill %d",
                 n_removed, n_removed * (double)kRes * kRes, n_restored, kThinWidth,
                 cv::countNonZero(prot), cv::countNonZero(blob), n_furn, n_sem_kept, n_thick_wall, n_sem_wall, n_sem_wall_outer, cv::countNonZero(ledge),
                 n_ledge_seed, n_ledge_runs, ledge_list.c_str(), cv::countNonZero(semp));
      if (thin_side)
        add_metric("grid side-aware wall redraw (WC_THIN_SIDE=%d): %d of %d centre-line cells one-sided (unknown space right behind their band), drawn from the surface backwards;%s %d cells (%.3f m2) fewer than the centred redraw",
                   thin_side, n_side_line, n_line, thin_side >= 2 ? " other cells drawn 1 cell wide except line ends;" : "",
                   n_side_fewer, n_side_fewer * (double)kRes * kRes);
    }
  }

  // ── 8. Final speck pass (env WC_SPECK_MAX_CELLS, default 20; 0 disables) ─
  // Steps after the CC filter (furniture gap fill, wall thinning) can leave tiny
  // isolated occupied fragments.  KP_02 GT-pose map (2026-11-16): 10 clusters
  // of 1-20 cells, all within 30 cm of a wall or furniture; the user called
  // them "noise speckles".  Every 8-connected occupied cluster of
  // <= WC_SPECK_MAX_CELLS cells (default 20 = 0.0125 m2, about 11 x 11 cm)
  // is cleared: to free if every cell around it is free, else to unknown.
  // Real furniture blobs are far larger (a small bin is ~140 cells).
  {
    int max_cells = 20;
    if (const char *e = std::getenv("WC_SPECK_MAX_CELLS")) max_cells = std::atoi(e);
    if (max_cells <= 0) {
      add_metric("grid final speck pass: off (WC_SPECK_MAX_CELLS=0)");
    } else {
      cv::Mat occ_mask(gh, gw, CV_8U, cv::Scalar(0));
      for (int r = 0; r < gh; ++r)
        for (int c = 0; c < gw; ++c)
          if (grid[r * gw + c] == 100) occ_mask.at<uint8_t>(r, c) = 255;
      cv::Mat sp_labels, sp_stats, sp_cent;
      const int n_sp_labels = cv::connectedComponentsWithStats(occ_mask, sp_labels, sp_stats, sp_cent, 8);
      std::vector<uint8_t> is_speck(n_sp_labels, 0), ring_unknown(n_sp_labels, 0);
      for (int l = 1; l < n_sp_labels; ++l)
        if (sp_stats.at<int>(l, cv::CC_STAT_AREA) <= max_cells) is_speck[l] = 1;
      for (int r = 0; r < gh; ++r)
        for (int c = 0; c < gw; ++c) {
          const int l = sp_labels.at<int>(r, c);
          if (l == 0 || !is_speck[l]) continue;
          for (int dr = -1; dr <= 1; ++dr)
            for (int dc = -1; dc <= 1; ++dc) {
              const int r2 = r + dr, c2 = c + dc;
              if (r2 < 0 || r2 >= gh || c2 < 0 || c2 >= gw) { ring_unknown[l] = 1; continue; }
              if (sp_labels.at<int>(r2, c2) != l && grid[r2 * gw + c2] == -1) ring_unknown[l] = 1;
            }
        }
      size_t n_specks = 0, n_cells = 0, n_free = 0;
      for (int l = 1; l < n_sp_labels; ++l)
        if (is_speck[l]) { ++n_specks; n_free += !ring_unknown[l]; }
      for (int r = 0; r < gh; ++r)
        for (int c = 0; c < gw; ++c) {
          const int l = sp_labels.at<int>(r, c);
          if (l == 0 || !is_speck[l]) continue;
          grid[r * gw + c] = ring_unknown[l] ? -1 : 0;
          ++n_cells;
        }
      printf("[grid] final speck pass: %zu clusters <= %d cells cleared (%zu cells)\n", n_specks, max_cells, n_cells);
      add_metric("grid final speck pass (WC_SPECK_MAX_CELLS=%d): %zu clusters <= %d cells cleared (%zu cells, %.3f m2; %zu to free, %zu next to unknown -> unknown)",
                 max_cells, n_specks, max_cells, n_cells, n_cells * (double)kRes * kRes, n_free, n_specks - n_free);
    }
  }
#endif  // WC_GRID_DIRECT_PROJECTION

  // ── 7. PCA rotation — orient map so widest extent is horizontal ──────────
  // Only with WC_GRID_ALIGN=pca; step 1 aligns the grid with WC_GRID_ALIGN=1.
  if (kGridAlign == 2) {
    // Encode grid into uint8 image: 255=occupied, 128=free, 0=unknown
    cv::Mat grid_mat(gh, gw, CV_8U, cv::Scalar(0));
    for (int r = 0; r < gh; ++r)
      for (int c = 0; c < gw; ++c) {
        int8_t v = grid[r * gw + c];
        grid_mat.at<uint8_t>(r, c) = (v == 100) ? 255u : (v == 0) ? 128u : 0u;
      }

    // Compute PCA on occupied wall cells — their distribution directly encodes
    // the building's structural orientation, more reliably than the trajectory.
    double mx = 0, my = 0;
    int n_occ = 0;
    for (int r = 0; r < gh; ++r)
      for (int c = 0; c < gw; ++c)
        if (grid[r * gw + c] == 100) { mx += c; my += r; ++n_occ; }

    if (n_occ > 1) {
      mx /= n_occ;
      my /= n_occ;
      double cxx = 0, cyy = 0, cxy = 0;
      for (int r = 0; r < gh; ++r)
        for (int c = 0; c < gw; ++c)
          if (grid[r * gw + c] == 100) {
            double dc = c - mx;
            double dr = r - my;
            cxx += dc * dc;
            cyy += dr * dr;
            cxy += dc * dr;
          }
      // Principal axis angle (radians, CCW from +col / +x)
      double angle_rad = 0.5 * std::atan2(2.0 * cxy, cxx - cyy);
      double angle_deg = angle_rad * 180.0 / M_PI;

      // Rotate grid image so the principal axis aligns with horizontal.
      // getRotationMatrix2D(+a) rotates content CW in standard y-up coords;
      // a pixel at angle θ from horizontal moves to horizontal when we pass +θ.
      cv::Point2f center((float)(gw * 0.5), (float)(gh * 0.5));
      cv::Mat M = cv::getRotationMatrix2D(center, angle_deg, 1.0);

      // New canvas large enough to contain the fully rotated image
      double abs_cos = std::abs(M.at<double>(0, 0));
      double abs_sin = std::abs(M.at<double>(0, 1));
      int new_w = (int)std::ceil(gh * abs_sin + gw * abs_cos);
      int new_h = (int)std::ceil(gh * abs_cos + gw * abs_sin);

      // Shift translation so rotated content is centered in the new canvas
      M.at<double>(0, 2) += (new_w - gw) * 0.5;
      M.at<double>(1, 2) += (new_h - gh) * 0.5;

      cv::Mat rotated;
      cv::warpAffine(grid_mat, rotated, M, cv::Size(new_w, new_h),
                     cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(0));

      // If portrait, rotate 90° CW to make landscape
      if (rotated.rows > rotated.cols) {
        cv::Mat landscape;
        cv::rotate(rotated, landscape, cv::ROTATE_90_CLOCKWISE);
        rotated = landscape;
        angle_deg += 90.0;
      }

      // Keep the world-space center of the grid fixed, update origin
      double old_cx = xmin + gw * 0.5 * kRes;
      double old_cy = ymin + gh * 0.5 * kRes;
      gw = rotated.cols;
      gh = rotated.rows;
      xmin = (float)(old_cx - gw * 0.5 * kRes);
      ymin = (float)(old_cy - gh * 0.5 * kRes);

      // Write rotated image back into the flat grid vector
      grid.assign((size_t)gw * (size_t)gh, (int8_t)-1);
      for (int r = 0; r < gh; ++r)
        for (int c = 0; c < gw; ++c) {
          uint8_t pv = rotated.at<uint8_t>(r, c);
          grid[r * gw + c] = (pv == 255u) ? (int8_t)100
                            : (pv == 128u) ? (int8_t)0
                                           : (int8_t)-1;
        }

      printf("[grid] PCA rotation %.1f deg → new size %d x %d cells\n",
             angle_deg, gw, gh);
    }
  }

  // Build Nav2 OccupancyGrid message.
  // Row 0 = min-y (south), data[r*w+c] = world (xmin+c*res, ymin+r*res).
  rtabmap_occupancy_grid_ = std::make_shared<nav_msgs::msg::OccupancyGrid>();
  {
    auto &info = rtabmap_occupancy_grid_->info;
    info.resolution           = kRes;
    info.width                = (uint32_t)gw;
    info.height               = (uint32_t)gh;
    info.origin.position.x    = xmin;
    info.origin.position.y    = ymin;
    info.origin.position.z    = 0.0;
    info.origin.orientation.w = 1.0;
    rtabmap_occupancy_grid_->data = std::vector<int8_t>(grid.begin(), grid.end());
  }

  {
    size_t n_occ = 0, n_free = 0, n_unk = 0;
    for (int8_t v : grid) {
      if (v == 100) ++n_occ;
      else if (v == 0) ++n_free;
      else ++n_unk;
    }
    const double cell_m2 = (double)kRes * kRes;
    add_metric("grid: %d x %d @ %.3f m  occupied=%zu (%.2f m2)  free=%zu (%.1f m2)  unknown=%zu  occ/free=%.4f",
               gw, gh, kRes, n_occ, n_occ * cell_m2, n_free, n_free * cell_m2, n_unk,
               n_free ? (double)n_occ / n_free : 0.0);
  }

  // ── scan cloud → PCD (streamed scan-by-scan, no voxelization) ───────────
  {
    size_t total_pts = 0;
    for (const auto &[nid, pts] : per_scan_xyz_) total_pts += pts.size();

    std::string cloud_path = path + "/cloud/" + timestamp_ + ".pcd";
    std::ofstream ofs(cloud_path, std::ios::binary);
    ofs << "# .PCD v0.7 - Point Cloud Data file format\n"
        << "VERSION 0.7\n"
        << "FIELDS x y z\n"
        << "SIZE 4 4 4\n"
        << "TYPE F F F\n"
        << "COUNT 1 1 1\n"
        << "WIDTH "    << total_pts << "\n"
        << "HEIGHT 1\n"
        << "VIEWPOINT 0 0 0 1 0 0 0\n"
        << "POINTS "   << total_pts << "\n"
        << "DATA binary\n";

    for (const auto &[nid, pts] : per_scan_xyz_)
      for (const auto &p : pts) {
        ofs.write(reinterpret_cast<const char*>(&p.x), 4);
        ofs.write(reinterpret_cast<const char*>(&p.y), 4);
        ofs.write(reinterpret_cast<const char*>(&p.z), 4);
      }
    ofs.close();
    printf("[cloud] Saved %zu points → %s\n", total_pts, cloud_path.c_str());
  }

  // ── 5. Save grid PGM + YAML ───────────────────────────────────────────
  {
    std::string grid_path = path + "/grid/" + grid_name;
    nav2_map_server::SaveParameters sp;
    sp.map_file_name   = grid_path;
    sp.image_format    = "pgm";
    sp.free_thresh     = 0.196;
    sp.occupied_thresh = 0.65;
    nav2_map_server::saveMapToFile(*rtabmap_occupancy_grid_, sp);
    printf("[grid] Saved grid → %s.{pgm,yaml}\n", grid_path.c_str());

    // Ground truth -> map transform, appended to the map YAML (map_server
    // ignores extra keys).  Fitted over the whole drive: graph node positions
    // vs /ground_truth/odom interpolated at the node stamps (SE(2) least
    // squares).  On four recordings that is 33–38 mm median error; anchoring on
    // /ground_truth/initial_pose alone (GT pose at the first node) gave 76–173 mm,
    // because the map rotation then hangs on the first node's graph heading
    // (~2° heading error per node).  initial_pose is still written for reference.
    // gt_heading_offset_deg = median(GT yaw − map heading after the fit): the
    // ceiling camera reads +2.4..+2.7° high against the map's headings (four
    // recordings); subtract it from GT yaw before comparing headings.
    // Bag: WC_GT_BAG, else the bag recorded in the same run, <db dir>/<db name>_mapping
    // (route_study_data layout: KP/mapping/01/KP_01.db + KP_01_mapping/), else the
    // older <db dir>/tf_<db name>.  Skipped without a bag.
    {
      std::string gt_bag;
      if (const char *e = std::getenv("WC_GT_BAG")) gt_bag = e;
      else {
        const std::string db = rtabmap_database_path_;
        const size_t sl = db.rfind('/');
        const std::string dir = sl == std::string::npos ? "." : db.substr(0, sl);
        std::string name = sl == std::string::npos ? db : db.substr(sl + 1);
        if (name.size() > 3 && name.compare(name.size() - 3, 3, ".db") == 0) name.resize(name.size() - 3);
        gt_bag = dir + "/" + name + "_mapping";
        if (access((gt_bag + "/metadata.yaml").c_str(), F_OK) != 0) gt_bag = dir + "/tf_" + name;
      }
      printf("[gt] ground truth bag: %s\n", gt_bag.c_str());
      auto first = viz_poses_.lower_bound(1);
      if (access((gt_bag + "/metadata.yaml").c_str(), F_OK) != 0) {
        add_metric("ground truth tf: no bag at %s (set WC_GT_BAG) — not added to the map yaml", gt_bag.c_str());
      } else if (first == viz_poses_.end()) {
        add_metric("ground truth tf: no graph nodes — not added to the map yaml");
      } else {
        auto nit0 = nodes.find(first->first);
        const double t_first = nit0 != nodes.end() ? nit0->second.getStamp() : 0.0;
        auto yaw_of = [](const geometry_msgs::msg::Quaternion &q) {
          return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
        };
        auto wrap = [](double a) { return std::atan2(std::sin(a), std::cos(a)); };
        struct GtS { double t, x, y, yaw; };
        std::vector<GtS> gt;
        bool have_ip = false;
        double ix = 0, iy = 0, iyaw = 0, it = 0;
        std::string gt_frame;
        try {
          rosbag2_cpp::Reader reader;
          rosbag2_storage::StorageOptions so;
          so.uri = gt_bag;
          so.storage_id = "mcap";
          reader.open(so);
          rosbag2_storage::StorageFilter filt;
          filt.topics = {"/ground_truth/initial_pose", "/ground_truth/odom"};
          reader.set_filter(filt);
          rclcpp::Serialization<geometry_msgs::msg::PoseWithCovarianceStamped> ser_ip;
          rclcpp::Serialization<nav_msgs::msg::Odometry> ser_od;
          while (reader.has_next()) {
            auto m = reader.read_next();
            rclcpp::SerializedMessage sm(*m->serialized_data);
            if (m->topic_name == "/ground_truth/odom") {
              nav_msgs::msg::Odometry msg;
              ser_od.deserialize_message(&sm, &msg);
              gt.push_back({msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec,
                            msg.pose.pose.position.x, msg.pose.pose.position.y, yaw_of(msg.pose.pose.orientation)});
              if (gt_frame.empty() && !msg.header.frame_id.empty()) gt_frame = msg.header.frame_id;
            } else if (m->topic_name == "/ground_truth/initial_pose") {
              geometry_msgs::msg::PoseWithCovarianceStamped msg;
              ser_ip.deserialize_message(&sm, &msg);
              const double t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec;
              if (t > t_first + 1.0 || (have_ip && t < it)) continue;   // last one before the recording
              ix = msg.pose.pose.position.x; iy = msg.pose.pose.position.y;
              iyaw = yaw_of(msg.pose.pose.orientation); it = t; have_ip = true;
            }
          }
        } catch (const std::exception &e) {
          printf("[gt] could not read %s: %s\n", gt_bag.c_str(), e.what());
        }
        if (gt_frame.empty()) gt_frame = "ground_truth";
        std::sort(gt.begin(), gt.end(), [](const GtS &a, const GtS &b) { return a.t < b.t; });
        // node positions (map) and GT interpolated at the node stamps (gaps <= 0.1 s)
        std::vector<std::array<double, 3>> mp, gp;
        for (const auto &[nid, P] : viz_poses_) {
          if (nid < 1) continue;
          auto nit = nodes.find(nid);
          if (nit == nodes.end() || gt.size() < 2) continue;
          const double t = nit->second.getStamp();
          auto hi = std::lower_bound(gt.begin(), gt.end(), t, [](const GtS &g, double v) { return g.t < v; });
          if (hi == gt.begin() || hi == gt.end()) continue;
          auto lo = hi - 1;
          if (hi->t - lo->t > 0.1) continue;
          const double u = (t - lo->t) / std::max(1e-9, hi->t - lo->t);
          mp.push_back({P.x(), P.y(), P.theta()});
          gp.push_back({lo->x + u * (hi->x - lo->x), lo->y + u * (hi->y - lo->y), lo->yaw + u * wrap(hi->yaw - lo->yaw)});
        }
        if (mp.size() < 50) {
          add_metric("ground truth tf: only %zu nodes with ground truth in %s — not added", mp.size(), gt_bag.c_str());
        } else {
          // SE(2) least squares: g = R m + t
          double mx = 0, my = 0, gx = 0, gy = 0;
          for (size_t k = 0; k < mp.size(); ++k) { mx += mp[k][0]; my += mp[k][1]; gx += gp[k][0]; gy += gp[k][1]; }
          mx /= mp.size(); my /= mp.size(); gx /= gp.size(); gy /= gp.size();
          double sc = 0, ss = 0;
          for (size_t k = 0; k < mp.size(); ++k) {
            const double ax = mp[k][0] - mx, ay = mp[k][1] - my, bx = gp[k][0] - gx, by = gp[k][1] - gy;
            sc += ax * bx + ay * by; ss += ax * by - ay * bx;
          }
          const double th = std::atan2(ss, sc), c = std::cos(th), sn = std::sin(th);
          const double tx = gx - (c * mx - sn * my), ty = gy - (sn * mx + c * my);
          std::vector<double> err, dh;
          for (size_t k = 0; k < mp.size(); ++k) {
            const double px = c * mp[k][0] - sn * mp[k][1] + tx, py = sn * mp[k][0] + c * mp[k][1] + ty;
            err.push_back(1000.0 * std::hypot(px - gp[k][0], py - gp[k][1]));
            dh.push_back(wrap(gp[k][2] - (th + mp[k][2])));
          }
          auto pct = [](std::vector<double> v, double q) {
            std::nth_element(v.begin(), v.begin() + (size_t)(q * (v.size() - 1)), v.end());
            return v[(size_t)(q * (v.size() - 1))];
          };
          const double e50 = pct(err, 0.5), e90 = pct(err, 0.9), hoff = pct(dh, 0.5);
          std::ofstream yf(grid_path + ".yaml", std::ios::app);
          yf << std::fixed << std::setprecision(6)
             << "\n"   // nav2's saveMapToFile leaves no trailing newline
             << "# Ground truth -> map: pose of the map frame in the ground-truth frame, fitted over the whole drive\n"
             << "# (graph node positions vs /ground_truth/odom).  static TF: parent gt_frame, child map,\n"
             << "# translation (x, y, 0), rotation yaw (rad) about z.\n"
             << "gt_frame: " << gt_frame << "\n"
             << "gt_to_map: {x: " << tx << ", y: " << ty << ", yaw: " << th << "}\n"
             << std::setprecision(1)
             << "gt_fit_error_mm: {median: " << e50 << ", p90: " << e90 << ", nodes: " << mp.size() << "}\n"
             << std::setprecision(3)
             << "# GT yaw minus map heading (deg); subtract from GT yaw before comparing headings.\n"
             << "gt_heading_offset_deg: " << hoff * 180.0 / M_PI << "\n";
          if (have_ip) {
            // reference only: the single-pose transform from initial_pose
            const rtabmap::Transform IP((float)ix, (float)iy, (float)(iyaw - hoff));
            const rtabmap::Transform N0(first->second.x(), first->second.y(), first->second.theta());
            const rtabmap::Transform Ti = IP * N0.inverse();
            yf << std::setprecision(6)
               << "# Reference only (less accurate): from /ground_truth/initial_pose alone (GT pose at the first node).\n"
               << "gt_initial_pose: {x: " << ix << ", y: " << iy << ", yaw: " << iyaw
               << ", stamp: " << std::setprecision(3) << it << "}\n" << std::setprecision(6)
               << "gt_to_map_from_initial_pose: {x: " << Ti.x() << ", y: " << Ti.y() << ", yaw: " << Ti.theta() << "}\n";
          }
          add_metric("ground truth tf: %s -> map  x %.4f y %.4f yaw %.3f deg  fitted over %zu nodes, error median %.0f mm p90 %.0f mm; GT heading offset %+.2f deg (written to the map yaml)",
                     gt_frame.c_str(), tx, ty, th * 180.0 / M_PI, mp.size(), e50, e90, hoff * 180.0 / M_PI);
        }
      }
    }
  }

  // ── Semantic overlay PNG: occupied cells coloured by majority group ─────
  // (skipped with WC_GRID_ALIGN=pca: the grid was re-rasterized after labelling)
  if (semantic_ && kGridAlign != 2 && sem_cell.size() == grid.size()) {
    const cv::Vec3b kCol[kSemCount] = {{95, 95, 95}, {20, 20, 20}, {0, 140, 255}, {255, 200, 0}, {120, 200, 120},
                                       {230, 180, 230}, {40, 40, 220}, {255, 0, 255}, {0, 200, 200}};
    const cv::Vec3b kFilled{150, 150, 255}, kFree{245, 245, 245}, kUnk{170, 170, 170};
    const int S = 3;
    cv::Mat img(gh * S, gw * S, CV_8UC3);
    std::array<size_t, kSemCount> occ_by{};
    for (int r = 0; r < gh; ++r)
      for (int c = 0; c < gw; ++c) {
        const size_t i = (size_t)r * gw + c;
        const int8_t v = grid[i];
        cv::Vec3b col = v < 0 ? kUnk : v == 0 ? kFree : sem_filled[i] ? kFilled : kCol[sem_cell[i]];
        if (v == 100) ++occ_by[sem_filled[i] ? (uint8_t)kSemFurniture : sem_cell[i]];
        img(cv::Rect(c * S, (gh - 1 - r) * S, S, S)).setTo(cv::Scalar(col[0], col[1], col[2]));
      }
    cv::Point prev(-1, -1);
    for (const auto &[id, T] : viz_poses_) {
      if (id <= 0) continue;
      const cv::Point2f q = rot(T.x(), T.y());
      const cv::Point pt((int)((q.x - xmin) / kRes * S), gh * S - 1 - (int)((q.y - ymin) / kRes * S));
      if (prev.x >= 0) cv::line(img, prev, pt, cv::Scalar(200, 160, 60), 1, cv::LINE_AA);
      prev = pt;
    }
    int ly = 14;
    auto legend = [&](const cv::Vec3b &col, const std::string &txt) {
      cv::rectangle(img, cv::Rect(6, ly - 10, 12, 12), cv::Scalar(col[0], col[1], col[2]), -1);
      cv::putText(img, txt, cv::Point(24, ly), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
      ly += 18;
    };
    std::string occ_line;
    size_t occ_tot = 0;
    for (size_t n : occ_by) occ_tot += n;
    for (int g = 0; g < kSemCount; ++g) {
      if (!occ_by[g]) continue;
      char b[96];
      std::snprintf(b, sizeof b, "%s %.2f m2", g == 0 ? "occupied, no label" : kSemNames[g], occ_by[g] * (double)kRes * kRes);
      legend(kCol[g], b);
      std::snprintf(b, sizeof b, "%s%s %.1f%%", occ_line.empty() ? "" : ", ", g == 0 ? "none" : kSemNames[g],
                    100.0 * occ_by[g] / std::max<size_t>(1, occ_tot));
      occ_line += b;
    }
    if (std::count(sem_filled.begin(), sem_filled.end(), 1)) legend(kFilled, "furniture fill (gaps closed)");
    const std::string sp = path + "/grid/" + grid_name + "_semantic.png";
    cv::imwrite(sp, img);
    printf("[sem] overlay → %s\n", sp.c_str());
    add_metric("semantic occupied cells by group (fill counted as furniture): %s", occ_line.c_str());
  }

  // ── 6. Tag overlay PNG ────────────────────────────────────────────────
  if (!tag_obs_.empty()) {
    const int S = 4;  // pixels per grid cell
    int iw = gw * S, ih = gh * S;
    cv::Mat img(ih, iw, CV_8UC3);
    for (int r = 0; r < gh; ++r)
      for (int c = 0; c < gw; ++c) {
        int8_t v = grid[r*gw+c];
        cv::Vec3b col = (v < 0)   ? cv::Vec3b{128,128,128}
                      : (v == 0)  ? cv::Vec3b{240,240,240}
                                  : cv::Vec3b{30,30,30};
        img(cv::Rect(c*S, ih-1-r*S-S+1, S, S)).setTo(cv::Scalar(col[0],col[1],col[2]));
      }

    // Helper: world XY → image pixel (through the same alignment as the grid,
    // so path and tags land on the walls they belong to).
    auto wp = [&](float x, float y) -> cv::Point {
      const cv::Point2f q = rot(x, y);
      return { (int)((q.x-xmin)/kRes*S), ih-1-(int)((q.y-ymin)/kRes*S) };
    };

    // Draw robot path.
    cv::Point prev(-1,-1);
    for (const auto &[id, T] : viz_poses_) {
      if (id <= 0) continue;
      cv::Point pt = wp(T.x(), T.y());
      bool in = pt.x>=0 && pt.x<iw && pt.y>=0 && pt.y<ih;
      if (in && prev.x >= 0)
        cv::line(img, prev, pt, cv::Scalar(140,140,140), 1, cv::LINE_AA);
      if (in)
        cv::circle(img, pt, 1, cv::Scalar(100,100,100), -1, cv::LINE_AA);
      prev = in ? pt : cv::Point(-1,-1);
    }

    // Draw tags: individual detections (dim), mean position (bright), std circle.
    int num_tags = (int)tag_obs_.size(), tag_idx = 0;
    for (auto &[tag_id, obs] : tag_obs_) {
      float hue = 360.0f * tag_idx / std::max(num_tags, 1);
      cv::Mat hsv(1,1,CV_8UC3,cv::Scalar((uint8_t)(hue/2),210,230));
      cv::Mat bgrc; cv::cvtColor(hsv, bgrc, cv::COLOR_HSV2BGR);
      cv::Vec3b c = bgrc.at<cv::Vec3b>(0,0);
      cv::Scalar color(c[0],c[1],c[2]), dim(c[0]*.4,c[1]*.4,c[2]*.4);
      int n = (int)obs.size();
      float mx=0,my=0;
      for (auto &o : obs) { mx+=o.x; my+=o.y; }
      mx/=n; my/=n;
      float sx=0,sy=0;
      for (auto &o : obs) { sx+=(o.x-mx)*(o.x-mx); sy+=(o.y-my)*(o.y-my); }
      float std_2d = std::sqrt((sx/n+sy/n)/2.0f);
      for (auto &o : obs) {
        cv::Point pt = wp(o.x,o.y);
        if (pt.x>=0&&pt.x<iw&&pt.y>=0&&pt.y<ih)
          cv::circle(img, pt, 3, dim, -1, cv::LINE_AA);
      }
      cv::Point mp = wp(mx,my);
      int r_px = (int)(std_2d/kRes*S);
      if (r_px > 1) cv::circle(img, mp, r_px, color, 1, cv::LINE_AA);
      cv::circle(img, mp, 7, cv::Scalar(0,0,0), -1, cv::LINE_AA);
      cv::circle(img, mp, 5, color, -1, cv::LINE_AA);
      if (mp.x>=0&&mp.x<iw&&mp.y>=0&&mp.y<ih)
        cv::putText(img, std::to_string(tag_id), mp+cv::Point(9,4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv::LINE_AA);
      ++tag_idx;
    }
    cv::putText(img, "dim=detection  bright=mean  circle=std  grey=robot path",
                {4, ih-6}, cv::FONT_HERSHEY_SIMPLEX, 0.38,
                cv::Scalar(100,100,100), 1, cv::LINE_AA);

    std::string tag_png = path + "/grid/" + grid_name + "_tags.png";
    cv::imwrite(tag_png, img);
    printf("[grid] Tag overlay → %s\n", tag_png.c_str());
  }

  // ── Copy-paste metrics block (also saved to <output>/metrics.txt) ─────
  {
    add_metric("pipeline: %s  (source sha256 %s)", PIPELINE_NAME, PIPELINE_SRC_SHA256);
    {
      // every WC_* setting this run used (env), sorted, so runs record their switches
      std::vector<std::string> env;
      for (char **e = environ; e && *e; ++e)
        if (std::strncmp(*e, "WC_", 3) == 0) env.emplace_back(*e);
      std::sort(env.begin(), env.end());
      std::string line;
      for (const auto &kv : env) line += (line.empty() ? "" : " ") + kv;
      add_metric("env: %s", line.empty() ? "(no WC_* settings — all defaults)" : line.c_str());
    }
    add_metric("output=%s  total runtime %.0f s", timestamp_.c_str(), run_timer_.elapsed());
    std::ofstream mf(path + "/metrics.txt");
    printf("\n===== METRICS (copy from here) =====\n");
    for (const auto &line : metrics_) {
      printf("%s\n", line.c_str());
      mf << line << "\n";
    }
    printf("===== END METRICS =====\n\n");
  }

  result.success   = true;
  result.timestamp = timestamp_;
  printf("[done] timestamp=%s\n", timestamp_.c_str());
}

// ---------------------------------------------------------------------------
// export_slam_toolbox_bag
// ---------------------------------------------------------------------------
// Writes a ROS2 mcap bag to <path>/slam_toolbox_input/ containing:
//   /tf_static  base_link → laser   (sensor localTransform, written once)
//   /tf         odom → base_link    (GTSAM-optimized pose per scan)
//   /scan       sensor_msgs/LaserScan in "laser" frame per scan
//
// Feed to slam_toolbox offline:
//   ros2 bag play <path>/slam_toolbox_input --topics /scan /tf /tf_static
//   ros2 launch slam_toolbox online_sync_launch.py   (params from config/)
// ---------------------------------------------------------------------------
void WCDatabaseExporterDev::export_slam_toolbox_bag(const std::string &path)
{
  // Sort nodes by timestamp so the bag is time-ordered.
  std::vector<std::pair<double, int>> time_nodes;
  for (const auto &[nid, pose] : optimizedPoses) {
    if (nid <= 0) continue;
    auto node_it = nodes.find(nid);
    if (node_it == nodes.end()) continue;
    double t = node_it->second.getStamp();
    if (t < 1e6) t = static_cast<double>(nid) * 0.1;
    time_nodes.push_back({t, nid});
  }
  std::sort(time_nodes.begin(), time_nodes.end());

  if (time_nodes.empty()) {
    printf("[slam_toolbox] No nodes to export\n");
    return;
  }

  std::string bag_dir = path + "/slam_toolbox_input";
  rosbag2_cpp::Writer writer;
  rosbag2_storage::StorageOptions storage_opts;
  storage_opts.uri        = bag_dir;
  storage_opts.storage_id = "mcap";
  try {
    writer.open(storage_opts);
  } catch (const std::exception &e) {
    printf("[slam_toolbox] Failed to open bag writer: %s\n", e.what());
    return;
  }

  // Helper: fill a TransformStamped from an RTABMap Transform.
  auto make_ts = [](const rtabmap::Transform &T,
                    int32_t sec, uint32_t nsec,
                    const std::string &parent,
                    const std::string &child) -> geometry_msgs::msg::TransformStamped {
    geometry_msgs::msg::TransformStamped ts;
    ts.header.stamp.sec     = sec;
    ts.header.stamp.nanosec = nsec;
    ts.header.frame_id      = parent;
    ts.child_frame_id       = child;
    Eigen::Quaternionf q    = T.getQuaternionf();
    ts.transform.translation.x = static_cast<double>(T.x());
    ts.transform.translation.y = static_cast<double>(T.y());
    ts.transform.translation.z = static_cast<double>(T.z());
    ts.transform.rotation.x    = static_cast<double>(q.x());
    ts.transform.rotation.y    = static_cast<double>(q.y());
    ts.transform.rotation.z    = static_cast<double>(q.z());
    ts.transform.rotation.w    = static_cast<double>(q.w());
    return ts;
  };

  // ── Pre-pass: determine canonical scan geometry ──────────────────────────
  // slam_toolbox requires every scan in the bag to have the same angle_min,
  // angle_max, and angle_increment.  Compute these once from the first scan
  // that carries valid RTABMap metadata; fall back to full-circle 720-bin
  // defaults if none do.
  float canon_a_min = -static_cast<float>(M_PI);
  float canon_a_max =  static_cast<float>(M_PI);
  float canon_a_inc = 2.0f * static_cast<float>(M_PI) / 720.0f;
  int   canon_n_bins = 720;

  for (const auto &[stamp, nid] : time_nodes) {
    auto node_it = nodes.find(nid);
    if (node_it == nodes.end()) continue;
    rtabmap::LaserScan sc;
    node_it->second.sensorData().uncompressData(nullptr, nullptr, &sc);
    if (sc.isEmpty()) continue;
    if (!std::isnan(sc.angleMin()) && !std::isnan(sc.angleIncrement()) && sc.angleIncrement() > 0.f) {
      canon_a_min  = sc.angleMin();
      canon_a_max  = sc.angleMax();
      canon_a_inc  = sc.angleIncrement();
      canon_n_bins = std::max(1, static_cast<int>(std::round((canon_a_max - canon_a_min) / canon_a_inc)) + 1);
      break;
    }
  }
  printf("[slam_toolbox] Canonical scan: %.3f→%.3f rad, inc=%.5f rad, %d bins\n",
         canon_a_min, canon_a_max, canon_a_inc, canon_n_bins);

  // Capture the sensor→base transform from the first valid scan so we can
  // bundle it into every /tf message.  Using /tf_static from a bag fails
  // because bag2 writes it with VOLATILE durability while tf2 subscribers
  // expect TRANSIENT_LOCAL — the static TF is never received and all scans
  // are dropped.  Including it on /tf each time sidesteps the QoS issue.
  rtabmap::Transform laser_to_base = rtabmap::Transform::getIdentity();
  bool laser_tf_captured = false;
  int  n_written = 0;

  for (const auto &[stamp, nid] : time_nodes) {
    auto node_it = nodes.find(nid);
    const rtabmap::Transform &pose = optimizedPoses.at(nid);

    rtabmap::LaserScan scan;
    node_it->second.sensorData().uncompressData(nullptr, nullptr, &scan);
    if (scan.isEmpty()) continue;

    if (!laser_tf_captured) {
      laser_to_base    = scan.localTransform();
      laser_tf_captured = true;
    }

    int64_t  stamp_ns = static_cast<int64_t>(stamp * 1e9);
    int32_t  sec      = static_cast<int32_t>(stamp_ns / 1000000000LL);
    uint32_t nsec     = static_cast<uint32_t>(stamp_ns % 1000000000LL);
    rclcpp::Time ros_t(sec, nsec, RCL_ROS_TIME);

    // Both transforms in one /tf message: odom→base_link + base_link→laser.
    // Bundling the sensor transform here avoids the /tf_static QoS problem.
    {
      tf2_msgs::msg::TFMessage msg;
      msg.transforms.push_back(make_ts(pose, sec, nsec, "gtsam_odom", "base_link"));
      msg.transforms.push_back(make_ts(laser_to_base, sec, nsec, "base_link", "laser"));
      writer.write(msg, "/tf", ros_t);
    }

    // LaserScan in "laser" frame: Cartesian (x,y) → polar (angle, range).
    // Always use the canonical geometry so every scan has the same bin count.
    {
      const cv::Mat &raw = scan.data();
      int n_pts = raw.cols;
      int ch    = raw.channels();
      if (n_pts == 0 || ch < 2) continue;

      sensor_msgs::msg::LaserScan ls;
      ls.header.stamp.sec     = sec;
      ls.header.stamp.nanosec = nsec;
      ls.header.frame_id      = "laser";
      ls.angle_min            = canon_a_min;
      ls.angle_max            = canon_a_max;
      ls.angle_increment      = canon_a_inc;
      ls.time_increment       = 0.f;
      ls.scan_time            = 0.1f;
      ls.range_min            = 0.05f;
      ls.range_max            = 25.f;
      ls.ranges.assign(canon_n_bins, std::numeric_limits<float>::infinity());

      for (int i = 0; i < n_pts; ++i) {
        const float *p = raw.ptr<float>(0) + i * ch;
        float x = p[0], y = p[1];
        float r = std::sqrt(x*x + y*y);
        if (!std::isfinite(r) || r < 0.02f || r > 25.f) continue;
        int idx = static_cast<int>(std::round((std::atan2(y, x) - canon_a_min) / canon_a_inc));
        if (idx >= 0 && idx < canon_n_bins)
          ls.ranges[idx] = std::min(ls.ranges[idx], r);
      }

      writer.write(ls, "/scan", rclcpp::Time(stamp_ns + 1000, RCL_ROS_TIME));
      ++n_written;
    }
  }

  printf("[slam_toolbox] Exported %d scans → %s\n", n_written, bag_dir.c_str());
  printf("[slam_toolbox] Run: scripts/run_slam_toolbox.sh %s\n", bag_dir.c_str());
}
