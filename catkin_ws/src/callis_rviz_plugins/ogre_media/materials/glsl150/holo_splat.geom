#version 150 compatibility

// Expands each GL_POINTS vertex into a camera-facing world-space quad
// with local coordinates in [-1, 1]^2 for smooth additive Gaussian splatting.
// Enforces a configurable screen-space minimum pixel radius so fine poles and
// distant silhouettes never alias or vanish when zoomed out, while close-up
// views preserve razor-sharp world-space voxel resolution.

uniform mat4 inverse_worldview_matrix;
uniform mat4 worldviewproj_matrix;
uniform mat4 projection_matrix;
uniform vec4 viewport_size;
uniform float splat_radius;
uniform float min_pixel_radius;

in gl_PerVertex {
  vec4 gl_Position;
  vec4 gl_FrontColor;
} gl_in[];

out vec4 gl_TexCoord[];

layout(points) in;
layout(triangle_strip, max_vertices = 4) out;

void emitCorner(vec2 corner, float radius)
{
  vec3 offset_world = mat3(inverse_worldview_matrix) * vec3(corner * radius, 0.0);
  vec4 world_pos = gl_in[0].gl_Position + vec4(offset_world, 0.0);
  gl_Position = worldviewproj_matrix * world_pos;
  gl_TexCoord[0] = vec4(corner, 0.0, 0.0);
  gl_FrontColor = gl_in[0].gl_FrontColor;
  EmitVertex();
}

void main()
{
  vec4 clip_center = worldviewproj_matrix * gl_in[0].gl_Position;
  if (clip_center.w <= 0.01) {
    return;
  }

  float proj_scale = max(abs(projection_matrix[1][1]) * viewport_size.y, 1.0);
  float min_world_radius = (max(min_pixel_radius, 0.0) * 2.0 * clip_center.w) / proj_scale;
  float eff_radius = min(max(splat_radius, min_world_radius), splat_radius * 2.5);

  emitCorner(vec2(-1.0, -1.0), eff_radius);
  emitCorner(vec2( 1.0, -1.0), eff_radius);
  emitCorner(vec2(-1.0,  1.0), eff_radius);
  emitCorner(vec2( 1.0,  1.0), eff_radius);
  EndPrimitive();
}
