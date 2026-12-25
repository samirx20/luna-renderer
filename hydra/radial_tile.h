// Radial Tiling on the processor: svm_more.slang's own lines (radial_tiling_shared.h), for svm_cpu.h.
#pragma once

#include <cmath>

namespace rostrum_heights::radial {

using std::abs, std::atan, std::atan2, std::cos, std::floor, std::sin, std::sqrt, std::tan;
constexpr float PI = 3.14159265358979f;
constexpr float TWO_PI = 6.28318530717959f;

struct float2 {
    float x, y;
    float2(float x_, float y_) : x(x_), y(y_) {}
};
inline float2 operator+(float2 a, float2 b) { return {a.x + b.x, a.y + b.y}; }
inline float2 operator*(float a, float2 b) { return {a * b.x, a * b.y}; }
struct float4 {
    float x, y, z, w;
    float4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
};
inline float lerp(float a, float b, float t) { return a + (b - a) * t; }
inline float frac(float v) { return v - floor(v); }
inline float svmSqr(float a) { return a * a; }

inline float4 svmRadialUneven(bool calculate_r_gon_parameter_field,
                                           bool calculate_max_unit_parameter,
                                           bool normalize_r_gon_parameter,
                                           float r_gon_sides,
                                           float r_gon_roundness,
                                           float2 coord,
                                           float l_coord)
{
  float x_axis_A_coord = atan2(coord.y, coord.x) + (coord.y < 0.0f ? 1.0f : 0.0f) * TWO_PI;
  float segment_divider_A_angle_bisector = PI / r_gon_sides;
  float segment_divider_A_next_segment_divider = 2.0f * segment_divider_A_angle_bisector;
  float segment_id = floor(x_axis_A_coord / segment_divider_A_next_segment_divider);
  float segment_divider_A_coord = x_axis_A_coord -
                                  segment_id * segment_divider_A_next_segment_divider;
  float segment_divider_A_bevel_start = segment_divider_A_angle_bisector -
                                        atan((1.0f - r_gon_roundness) *
                                              tan(segment_divider_A_angle_bisector));
  float last_angle_bisector_A_x_axis = PI -
                                       floor(r_gon_sides) * segment_divider_A_angle_bisector;
  float last_segment_divider_A_x_axis = 2.0f * last_angle_bisector_A_x_axis;
  float inner_last_bevel_start_A_x_axis = last_angle_bisector_A_x_axis -
                                          atan((1.0f - r_gon_roundness) *
                                                tan(last_angle_bisector_A_x_axis));
  float l_last_circle_radius = r_gon_roundness * tan(last_angle_bisector_A_x_axis) /
                               tan(0.5f * (segment_divider_A_angle_bisector +
                                                  last_angle_bisector_A_x_axis));
  float2 last_circle_center = float2(
      (cos(inner_last_bevel_start_A_x_axis) /
       cos(last_angle_bisector_A_x_axis - inner_last_bevel_start_A_x_axis)) -
          l_last_circle_radius * cos(last_angle_bisector_A_x_axis),
      l_last_circle_radius * sin(last_angle_bisector_A_x_axis) -
          (sin(inner_last_bevel_start_A_x_axis) /
           cos(last_angle_bisector_A_x_axis - inner_last_bevel_start_A_x_axis)));
  float2 outer_last_bevel_start = last_circle_center +
                                  l_last_circle_radius *
                                      float2(cos(segment_divider_A_angle_bisector),
                                                  sin(segment_divider_A_angle_bisector));
  float x_axis_A_outer_last_bevel_start = atan(outer_last_bevel_start.y /
                                                outer_last_bevel_start.x);
  float outer_last_bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                                  x_axis_A_outer_last_bevel_start;
  if ((x_axis_A_coord >= x_axis_A_outer_last_bevel_start) &&
      (x_axis_A_coord < TWO_PI - last_segment_divider_A_x_axis - x_axis_A_outer_last_bevel_start))
  {
    float bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                         segment_divider_A_bevel_start;
    if (((segment_divider_A_coord >= segment_divider_A_bevel_start) &&
         (segment_divider_A_coord <
          segment_divider_A_next_segment_divider - segment_divider_A_bevel_start)) ||
        (x_axis_A_coord >=
         TWO_PI - last_segment_divider_A_x_axis - segment_divider_A_bevel_start) ||
        (x_axis_A_coord < segment_divider_A_bevel_start))
    {
      float l_angle_bisector = 0.0f;
      float r_gon_parameter = 0.0f;
      float max_unit_parameter = 0.0f;
      l_angle_bisector = l_coord *
                         cos(segment_divider_A_angle_bisector - segment_divider_A_coord);
      float spline_start_A_bevel_start = (1.0f - r_gon_roundness) *
                                         segment_divider_A_bevel_start;
      if ((x_axis_A_coord >=
           TWO_PI - last_segment_divider_A_x_axis - segment_divider_A_angle_bisector) ||
          (x_axis_A_coord < segment_divider_A_angle_bisector))
      {
        float effective_roundness = 1.0f - tan(segment_divider_A_angle_bisector -
                                                      x_axis_A_outer_last_bevel_start) /
                                                     tan(segment_divider_A_angle_bisector);
        float spline_start_outer_last_bevel_start = (1.0f - effective_roundness) *
                                                    x_axis_A_outer_last_bevel_start;
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector * tan(abs(segment_divider_A_angle_bisector -
                                                          segment_divider_A_coord));
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -1.0f;
          }
          if (normalize_r_gon_parameter) {
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(outer_last_bevel_start_A_angle_bisector) +
                spline_start_outer_last_bevel_start *
                    (0.5f * l_angle_bisector + 0.5f) +
                effective_roundness * x_axis_A_outer_last_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
        }
      }
      else {
        float spline_start_A_bevel_start = (1.0f - r_gon_roundness) *
                                           segment_divider_A_bevel_start;
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector * tan(abs(segment_divider_A_angle_bisector -
                                                          segment_divider_A_coord));
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -1.0f;
          }
          if (normalize_r_gon_parameter) {
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start * (0.5f * l_angle_bisector + 0.5f) +
                r_gon_roundness * segment_divider_A_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
        }
      }
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = l_angle_bisector *
                          tan(abs(segment_divider_A_angle_bisector - segment_divider_A_coord));
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -1.0f;
        }
        if (normalize_r_gon_parameter) {
          if ((x_axis_A_coord >=
               TWO_PI - last_segment_divider_A_x_axis - segment_divider_A_angle_bisector) ||
              (x_axis_A_coord < segment_divider_A_angle_bisector))
          {
            float effective_roundness = 1.0f - tan(segment_divider_A_angle_bisector -
                                                          x_axis_A_outer_last_bevel_start) /
                                                         tan(segment_divider_A_angle_bisector);
            float spline_start_outer_last_bevel_start = (1.0f - effective_roundness) *
                                                        x_axis_A_outer_last_bevel_start;
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(outer_last_bevel_start_A_angle_bisector) +
                spline_start_outer_last_bevel_start *
                    (0.5f * l_angle_bisector + 0.5f) +
                effective_roundness * x_axis_A_outer_last_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
          else {
            float spline_start_A_bevel_start = (1.0f - r_gon_roundness) *
                                               segment_divider_A_bevel_start;
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start * (0.5f * l_angle_bisector + 0.5f) +
                r_gon_roundness * segment_divider_A_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
        }
      }
      if (calculate_max_unit_parameter) {
        max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                             r_gon_roundness * segment_divider_A_bevel_start;
      }
      return float4(l_angle_bisector,
                         r_gon_parameter,
                         max_unit_parameter,
                         segment_id * segment_divider_A_next_segment_divider +
                             segment_divider_A_angle_bisector);
    }
    else {
      
      float nearest_segment_divider_SA_coord = segment_divider_A_coord -
                                               (segment_divider_A_coord >
                                                     segment_divider_A_angle_bisector ? 1.0f : 0.0f) *
                                                   segment_divider_A_next_segment_divider;
      float l_angle_bisector = 0.0f;
      float r_gon_parameter = 0.0f;
      float max_unit_parameter = 0.0f;
      float l_circle_center = (1.0f - r_gon_roundness) /
                              cos(segment_divider_A_angle_bisector);
      float l_coord_R_l_bevel_start = cos(nearest_segment_divider_SA_coord) * l_circle_center +
                                      sqrt(svmSqr(cos(nearest_segment_divider_SA_coord) *
                                                l_circle_center) +
                                            svmSqr(r_gon_roundness) - svmSqr(l_circle_center));
      l_angle_bisector = l_coord / l_coord_R_l_bevel_start;
      float spline_start_A_bevel_start = (1.0f - r_gon_roundness) *
                                         segment_divider_A_bevel_start;
      if (calculate_r_gon_parameter_field) {
        float coord_A_bevel_start = segment_divider_A_bevel_start -
                                    abs(nearest_segment_divider_SA_coord);
        r_gon_parameter = l_coord * sin(bevel_start_A_angle_bisector);
        if (coord_A_bevel_start < spline_start_A_bevel_start) {
          r_gon_parameter += l_coord * cos(bevel_start_A_angle_bisector) * coord_A_bevel_start +
                             0.5f *
                                 (1.0f - l_coord * cos(bevel_start_A_angle_bisector)) *
                                 svmSqr(coord_A_bevel_start) / spline_start_A_bevel_start;
        }
        else {
          r_gon_parameter += spline_start_A_bevel_start *
                                 (0.5f * l_coord * cos(bevel_start_A_angle_bisector) -
                                  0.5f) +
                             coord_A_bevel_start;
        }
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -1.0f;
        }
        if (normalize_r_gon_parameter) {
          float normalize_based_on_l_angle_bisector =
              l_angle_bisector * tan(bevel_start_A_angle_bisector) +
              spline_start_A_bevel_start * (0.5f * l_angle_bisector + 0.5f) +
              r_gon_roundness * segment_divider_A_bevel_start;
          float normalize_based_on_l_coord =
              l_coord * sin(bevel_start_A_angle_bisector) +
              spline_start_A_bevel_start *
                  (0.5f * l_coord * cos(bevel_start_A_angle_bisector) + 0.5f) +
              r_gon_roundness * segment_divider_A_bevel_start;
          
          r_gon_parameter /= lerp(normalize_based_on_l_angle_bisector,
                                 normalize_based_on_l_coord,
                                 coord_A_bevel_start / segment_divider_A_bevel_start);
        }
      }
      if (calculate_max_unit_parameter) {
        max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                             r_gon_roundness * segment_divider_A_bevel_start;
      }
      return float4(l_angle_bisector,
                         r_gon_parameter,
                         max_unit_parameter,
                         segment_id * segment_divider_A_next_segment_divider +
                             segment_divider_A_angle_bisector);
    }
  }
  else {
    float inner_last_bevel_start_A_last_angle_bisector = last_angle_bisector_A_x_axis -
                                                         inner_last_bevel_start_A_x_axis;
    if ((x_axis_A_coord >=
         TWO_PI - last_segment_divider_A_x_axis + inner_last_bevel_start_A_x_axis) &&
        (x_axis_A_coord < TWO_PI - inner_last_bevel_start_A_x_axis))
    {
      float l_angle_bisector = 0.0f;
      float r_gon_parameter = 0.0f;
      float max_unit_parameter = 0.0f;
      float l_angle_bisector_R_l_last_angle_bisector = cos(segment_divider_A_angle_bisector) /
                                                       cos(last_angle_bisector_A_x_axis);
      float l_last_angle_bisector = l_coord *
                                    cos(last_angle_bisector_A_x_axis - segment_divider_A_coord);
      l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector;
      float spline_start_A_bevel_start = (1.0f - r_gon_roundness) *
                                         inner_last_bevel_start_A_x_axis;
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector *
                          tan(abs(last_angle_bisector_A_x_axis - segment_divider_A_coord));
        if (segment_divider_A_coord < last_angle_bisector_A_x_axis) {
          r_gon_parameter *= -1.0f;
        }
        if (normalize_r_gon_parameter) {
          float normalize_based_on_l_l_angle_bisector =
              l_angle_bisector_R_l_last_angle_bisector *
              (l_last_angle_bisector * tan(inner_last_bevel_start_A_last_angle_bisector) +
               spline_start_A_bevel_start * (0.5f * l_last_angle_bisector + 0.5f) +
               r_gon_roundness * inner_last_bevel_start_A_x_axis);
          r_gon_parameter /= normalize_based_on_l_l_angle_bisector;
        }
      }
      if (calculate_max_unit_parameter) {
        max_unit_parameter = tan(inner_last_bevel_start_A_last_angle_bisector) +
                             l_angle_bisector_R_l_last_angle_bisector *
                                 (spline_start_A_bevel_start *
                                      ((0.5f / l_angle_bisector_R_l_last_angle_bisector) +
                                       0.5f) +
                                  r_gon_roundness * inner_last_bevel_start_A_x_axis);
      }
      return float4(l_angle_bisector,
                         r_gon_parameter,
                         max_unit_parameter,
                         segment_id * segment_divider_A_next_segment_divider +
                             last_angle_bisector_A_x_axis);
    }
    else {
      
      float nearest_segment_divider_MSA_coord = atan2(coord.y, coord.x);
      if ((x_axis_A_coord >=
           TWO_PI - last_segment_divider_A_x_axis - x_axis_A_outer_last_bevel_start) &&
          (x_axis_A_coord < TWO_PI - last_angle_bisector_A_x_axis))
      {
        nearest_segment_divider_MSA_coord += last_segment_divider_A_x_axis;
        nearest_segment_divider_MSA_coord *= -1.0f;
      }
      float l_angle_bisector = 0.0f;
      float r_gon_parameter = 0.0f;
      float max_unit_parameter = 0.0f;
      float x_axis_A_angle_bisector = 0.0f;
      float l_coord_R_l_last_angle_bisector =
          sin(nearest_segment_divider_MSA_coord) * last_circle_center.y +
          cos(nearest_segment_divider_MSA_coord) * last_circle_center.x +
          sqrt(svmSqr(sin(nearest_segment_divider_MSA_coord) * last_circle_center.y +
                    cos(nearest_segment_divider_MSA_coord) * last_circle_center.x) +
                svmSqr(l_last_circle_radius) - svmSqr(last_circle_center.x) - svmSqr(last_circle_center.y));
      float l_angle_bisector_R_l_last_angle_bisector = cos(segment_divider_A_angle_bisector) /
                                                       cos(last_angle_bisector_A_x_axis);
      float l_last_angle_bisector = l_coord / l_coord_R_l_last_angle_bisector;
      l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector;
      if (nearest_segment_divider_MSA_coord < 0.0f) {
        float spline_start_A_bevel_start = (1.0f - r_gon_roundness) *
                                           inner_last_bevel_start_A_x_axis;
        if (calculate_r_gon_parameter_field) {
          float coord_A_bevel_start = inner_last_bevel_start_A_x_axis -
                                      abs(nearest_segment_divider_MSA_coord);
          r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector * l_coord *
                            sin(inner_last_bevel_start_A_last_angle_bisector);
          if (coord_A_bevel_start < spline_start_A_bevel_start) {
            r_gon_parameter +=
                l_angle_bisector_R_l_last_angle_bisector *
                (l_coord * cos(inner_last_bevel_start_A_last_angle_bisector) *
                     coord_A_bevel_start +
                 0.5f *
                     (1.0f - l_coord * cos(inner_last_bevel_start_A_last_angle_bisector)) *
                     svmSqr(coord_A_bevel_start) / spline_start_A_bevel_start);
          }
          else {
            r_gon_parameter += l_angle_bisector_R_l_last_angle_bisector *
                               (spline_start_A_bevel_start *
                                    (0.5f * l_coord *
                                         cos(inner_last_bevel_start_A_last_angle_bisector) -
                                     0.5f) +
                                coord_A_bevel_start);
          }
          if (segment_divider_A_coord < last_angle_bisector_A_x_axis) {
            r_gon_parameter *= -1.0f;
          }
          if (normalize_r_gon_parameter) {
            float normalize_based_on_l_l_angle_bisector =
                l_last_angle_bisector * tan(inner_last_bevel_start_A_last_angle_bisector) +
                spline_start_A_bevel_start * (0.5f * l_last_angle_bisector + 0.5f) +
                r_gon_roundness * inner_last_bevel_start_A_x_axis;
            float normalize_based_on_l_coord =
                l_coord * sin(inner_last_bevel_start_A_last_angle_bisector) +
                spline_start_A_bevel_start *
                    (0.5f * l_coord * cos(inner_last_bevel_start_A_last_angle_bisector) +
                     0.5f) +
                r_gon_roundness * inner_last_bevel_start_A_x_axis;
            
            r_gon_parameter /= l_angle_bisector_R_l_last_angle_bisector *
                               lerp(normalize_based_on_l_l_angle_bisector,
                                   normalize_based_on_l_coord,
                                   coord_A_bevel_start / inner_last_bevel_start_A_x_axis);
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tan(inner_last_bevel_start_A_last_angle_bisector) +
                               l_angle_bisector_R_l_last_angle_bisector *
                                   (spline_start_A_bevel_start *
                                        ((0.5f / l_angle_bisector_R_l_last_angle_bisector) +
                                         0.5f) +
                                    r_gon_roundness * inner_last_bevel_start_A_x_axis);
        }
        x_axis_A_angle_bisector = segment_id * segment_divider_A_next_segment_divider +
                                  last_angle_bisector_A_x_axis;
      }
      else {
        float effective_roundness = 1.0f - tan(segment_divider_A_angle_bisector -
                                                      x_axis_A_outer_last_bevel_start) /
                                                     tan(segment_divider_A_angle_bisector);
        float spline_start_outer_last_bevel_start = (1.0f - effective_roundness) *
                                                    x_axis_A_outer_last_bevel_start;
        if (calculate_r_gon_parameter_field) {
          float coord_A_bevel_start = x_axis_A_outer_last_bevel_start -
                                      abs(nearest_segment_divider_MSA_coord);
          r_gon_parameter = l_coord * sin(outer_last_bevel_start_A_angle_bisector);
          if (coord_A_bevel_start < spline_start_outer_last_bevel_start) {
            r_gon_parameter += l_coord * cos(outer_last_bevel_start_A_angle_bisector) *
                                   coord_A_bevel_start +
                               0.5f *
                                   (1.0f -
                                    l_coord * cos(outer_last_bevel_start_A_angle_bisector)) *
                                   svmSqr(coord_A_bevel_start) / spline_start_outer_last_bevel_start;
          }
          else {
            r_gon_parameter += spline_start_outer_last_bevel_start *
                                   (0.5f * l_coord *
                                        cos(outer_last_bevel_start_A_angle_bisector) -
                                    0.5f) +
                               coord_A_bevel_start;
          }
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -1.0f;
          }
          if (normalize_r_gon_parameter) {
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(outer_last_bevel_start_A_angle_bisector) +
                spline_start_outer_last_bevel_start *
                    (0.5f * l_angle_bisector + 0.5f) +
                effective_roundness * x_axis_A_outer_last_bevel_start;
            float normalize_based_on_l_coord =
                l_coord * sin(outer_last_bevel_start_A_angle_bisector) +
                spline_start_outer_last_bevel_start *
                    (0.5f * l_coord * cos(outer_last_bevel_start_A_angle_bisector) +
                     0.5f) +
                effective_roundness * x_axis_A_outer_last_bevel_start;
            
            r_gon_parameter /= lerp(normalize_based_on_l_angle_bisector,
                                   normalize_based_on_l_coord,
                                   coord_A_bevel_start / x_axis_A_outer_last_bevel_start);
          }
        }
        if (calculate_max_unit_parameter) {
          float bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                               segment_divider_A_bevel_start;
          float spline_start_A_bevel_start = (1.0f - r_gon_roundness) *
                                             segment_divider_A_bevel_start;
          max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                               r_gon_roundness * segment_divider_A_bevel_start;
        }
        x_axis_A_angle_bisector = segment_id * segment_divider_A_next_segment_divider +
                                  segment_divider_A_angle_bisector;
      }
      return float4(
          l_angle_bisector, r_gon_parameter, max_unit_parameter, x_axis_A_angle_bisector);
    }
  }
}

inline float4 svmRadial(bool calculate_r_gon_parameter_field,
                                          bool calculate_max_unit_parameter,
                                          bool normalize_r_gon_parameter,
                                          float r_gon_sides,
                                          float r_gon_roundness,
                                          float2 coord)
{
  float l_coord = sqrt(svmSqr(coord.x) + svmSqr(coord.y));
  float4 out_variables(0.0f, 0.0f, 0.0f, 0.0f);
  if (frac(r_gon_sides) == 0.0f) {
    float x_axis_A_coord = atan2(coord.y, coord.x) + (coord.y < 0.0f ? 1.0f : 0.0f) * TWO_PI;
    float segment_divider_A_angle_bisector = PI / r_gon_sides;
    float segment_divider_A_next_segment_divider = 2.0f * segment_divider_A_angle_bisector;
    float segment_id = floor(x_axis_A_coord / segment_divider_A_next_segment_divider);
    float segment_divider_A_coord = x_axis_A_coord -
                                    segment_id * segment_divider_A_next_segment_divider;
    if (r_gon_roundness == 0.0f) {
      float l_angle_bisector = 0.0f;
      float r_gon_parameter = 0.0f;
      float max_unit_parameter = 0.0f;
      l_angle_bisector = l_coord *
                         cos(segment_divider_A_angle_bisector - segment_divider_A_coord);
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = l_angle_bisector *
                          tan(abs(segment_divider_A_angle_bisector - segment_divider_A_coord));
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -1.0f;
        }
        if (normalize_r_gon_parameter && (r_gon_sides != 2.0f) &&
            (l_angle_bisector != 0.0f))
        {
          r_gon_parameter /= l_angle_bisector * tan(segment_divider_A_angle_bisector);
        }
      }
      if (calculate_max_unit_parameter) {
        max_unit_parameter = (r_gon_sides != 2.0f) ? tan(segment_divider_A_angle_bisector) :
                                                           0.0f;
      }
      out_variables = float4(l_angle_bisector,
                                  r_gon_parameter,
                                  max_unit_parameter,
                                  segment_id * segment_divider_A_next_segment_divider +
                                      segment_divider_A_angle_bisector);
    }
    else if (r_gon_roundness == 1.0f) {
      float r_gon_parameter = 0.0f;
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = abs(segment_divider_A_angle_bisector - segment_divider_A_coord);
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -1.0f;
        }
        if (normalize_r_gon_parameter) {
          r_gon_parameter /= segment_divider_A_angle_bisector;
        }
      }
      out_variables = float4(l_coord,
                                  r_gon_parameter,
                                  segment_divider_A_angle_bisector,
                                  segment_id * segment_divider_A_next_segment_divider +
                                      segment_divider_A_angle_bisector);
    }
    else {
      float segment_divider_A_bevel_start = segment_divider_A_angle_bisector -
                                            atan((1.0f - r_gon_roundness) *
                                                  tan(segment_divider_A_angle_bisector));
      float bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                           segment_divider_A_bevel_start;
      if ((segment_divider_A_coord >=
           segment_divider_A_next_segment_divider - segment_divider_A_bevel_start) ||
          (segment_divider_A_coord < segment_divider_A_bevel_start))
      {
        
        float nearest_segment_divider_SA_coord = segment_divider_A_coord -
                                                 (segment_divider_A_coord >
                                                       segment_divider_A_angle_bisector ? 1.0f : 0.0f) *
                                                     segment_divider_A_next_segment_divider;
        float l_angle_bisector = 0.0f;
        float r_gon_parameter = 0.0f;
        float max_unit_parameter = 0.0f;
        float l_circle_center = (1.0f - r_gon_roundness) /
                                cos(segment_divider_A_angle_bisector);
        float l_coord_R_l_bevel_start = cos(nearest_segment_divider_SA_coord) * l_circle_center +
                                        sqrt(svmSqr(cos(nearest_segment_divider_SA_coord) *
                                                  l_circle_center) +
                                              svmSqr(r_gon_roundness) - svmSqr(l_circle_center));
        l_angle_bisector = l_coord / l_coord_R_l_bevel_start;
        float spline_start_A_bevel_start = (1.0f - r_gon_roundness) *
                                           segment_divider_A_bevel_start;
        if (calculate_r_gon_parameter_field) {
          float coord_A_bevel_start = segment_divider_A_bevel_start -
                                      abs(nearest_segment_divider_SA_coord);
          r_gon_parameter = l_coord * sin(bevel_start_A_angle_bisector);
          if (coord_A_bevel_start < spline_start_A_bevel_start) {
            r_gon_parameter += l_coord * cos(bevel_start_A_angle_bisector) * coord_A_bevel_start +
                               0.5f *
                                   (1.0f - l_coord * cos(bevel_start_A_angle_bisector)) *
                                   svmSqr(coord_A_bevel_start) / spline_start_A_bevel_start;
          }
          else {
            r_gon_parameter += spline_start_A_bevel_start *
                                   (0.5f * l_coord * cos(bevel_start_A_angle_bisector) -
                                    0.5f) +
                               coord_A_bevel_start;
          }
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -1.0f;
          }
          if (normalize_r_gon_parameter) {
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start * (0.5f * l_angle_bisector + 0.5f) +
                r_gon_roundness * segment_divider_A_bevel_start;
            float normalize_based_on_l_coord =
                l_coord * sin(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start *
                    (0.5f * l_coord * cos(bevel_start_A_angle_bisector) + 0.5f) +
                r_gon_roundness * segment_divider_A_bevel_start;
            
            r_gon_parameter /= lerp(normalize_based_on_l_angle_bisector,
                                   normalize_based_on_l_coord,
                                   coord_A_bevel_start / segment_divider_A_bevel_start);
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                               r_gon_roundness * segment_divider_A_bevel_start;
        }
        out_variables = float4(l_angle_bisector,
                                    r_gon_parameter,
                                    max_unit_parameter,
                                    segment_id * segment_divider_A_next_segment_divider +
                                        segment_divider_A_angle_bisector);
      }
      else {
        float l_angle_bisector = 0.0f;
        float r_gon_parameter = 0.0f;
        float max_unit_parameter = 0.0f;
        l_angle_bisector = l_coord *
                           cos(segment_divider_A_angle_bisector - segment_divider_A_coord);
        float spline_start_A_bevel_start = (1.0f - r_gon_roundness) *
                                           segment_divider_A_bevel_start;
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector * tan(abs(segment_divider_A_angle_bisector -
                                                          segment_divider_A_coord));
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -1.0f;
          }
          if (normalize_r_gon_parameter) {
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start * (0.5f * l_angle_bisector + 0.5f) +
                r_gon_roundness * segment_divider_A_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                               r_gon_roundness * segment_divider_A_bevel_start;
        }
        out_variables = float4(l_angle_bisector,
                                    r_gon_parameter,
                                    max_unit_parameter,
                                    segment_id * segment_divider_A_next_segment_divider +
                                        segment_divider_A_angle_bisector);
      }
    }
  }
  else {
    if (r_gon_roundness == 0.0f) {
      float x_axis_A_coord = atan2(coord.y, coord.x) + (coord.y < 0.0f ? 1.0f : 0.0f) * TWO_PI;
      float segment_divider_A_angle_bisector = PI / r_gon_sides;
      float segment_divider_A_next_segment_divider = 2.0f * segment_divider_A_angle_bisector;
      float segment_id = floor(x_axis_A_coord / segment_divider_A_next_segment_divider);
      float segment_divider_A_coord = x_axis_A_coord -
                                      segment_id * segment_divider_A_next_segment_divider;
      float last_angle_bisector_A_x_axis = PI -
                                           floor(r_gon_sides) * segment_divider_A_angle_bisector;
      float last_segment_divider_A_x_axis = 2.0f * last_angle_bisector_A_x_axis;
      if (x_axis_A_coord < TWO_PI - last_segment_divider_A_x_axis) {
        float l_angle_bisector = 0.0f;
        float r_gon_parameter = 0.0f;
        float max_unit_parameter = 0.0f;
        l_angle_bisector = l_coord *
                           cos(segment_divider_A_angle_bisector - segment_divider_A_coord);
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector * tan(abs(segment_divider_A_angle_bisector -
                                                          segment_divider_A_coord));
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -1.0f;
          }
          if (normalize_r_gon_parameter && (l_angle_bisector != 0.0f)) {
            r_gon_parameter /= l_angle_bisector * tan(segment_divider_A_angle_bisector);
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tan(segment_divider_A_angle_bisector);
        }
        out_variables = float4(l_angle_bisector,
                                    r_gon_parameter,
                                    max_unit_parameter,
                                    segment_id * segment_divider_A_next_segment_divider +
                                        segment_divider_A_angle_bisector);
      }
      else {
        float l_angle_bisector = 0.0f;
        float r_gon_parameter = 0.0f;
        float max_unit_parameter = 0.0f;
        float l_angle_bisector_R_l_last_angle_bisector = cos(segment_divider_A_angle_bisector) /
                                                         cos(last_angle_bisector_A_x_axis);
        float l_last_angle_bisector = l_coord *
                                      cos(last_angle_bisector_A_x_axis - segment_divider_A_coord);
        l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector;
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector *
                            tan(abs(last_angle_bisector_A_x_axis - segment_divider_A_coord));
          if (segment_divider_A_coord < last_angle_bisector_A_x_axis) {
            r_gon_parameter *= -1.0f;
          }
          if (normalize_r_gon_parameter) {
            r_gon_parameter /= l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector *
                               tan(last_angle_bisector_A_x_axis);
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tan(last_angle_bisector_A_x_axis);
        }
        out_variables = float4(l_angle_bisector,
                                    r_gon_parameter,
                                    max_unit_parameter,
                                    segment_id * segment_divider_A_next_segment_divider +
                                        last_angle_bisector_A_x_axis);
      }
    }
    else {
      out_variables = svmRadialUneven(calculate_r_gon_parameter_field,
                                                                 calculate_max_unit_parameter,
                                                                 normalize_r_gon_parameter,
                                                                 r_gon_sides,
                                                                 r_gon_roundness,
                                                                 coord,
                                                                 l_coord);
    }
  }
  if ((coord.x == 0.0f) && (coord.y == 0.0f)) {
    out_variables.y = 0.0f;
  }
  if (normalize_r_gon_parameter) {
    out_variables.y = 0.5f * out_variables.y + 0.5f;
  }
  else {
    out_variables.x -= 1.0f;
  }
  return out_variables;
}

inline float svmRadialSegment(float r_gon_sides, float2 coord)
{
  return floor(r_gon_sides *
                ((atan2(coord.y, coord.x) / TWO_PI) + (coord.y < 0.0f ? 1.0f : 0.0f)));
}

}  // namespace rostrum_heights::radial
