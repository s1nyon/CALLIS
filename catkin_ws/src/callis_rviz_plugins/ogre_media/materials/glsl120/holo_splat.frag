#version 120

// Additive-emissive Gaussian splat fragment shader replicating EPIC/FUEL
// holographic X-ray glow directly in RViz OGRE 1.9.

uniform float energy_gain;
uniform float gaussian_sigma;
uniform float chroma_boost;

void main()
{
  vec2 d = gl_TexCoord[0].xy;
  float r2 = dot(d, d);
  if (r2 >= 1.0) {
    discard;
  }

  float denom = max(2.0 * gaussian_sigma * gaussian_sigma, 0.01);
  // Pure Gaussian splat with smooth outer edge taper (no hard ring, maximum glow efficiency)
  float edge = smoothstep(1.0, 0.55, r2);
  float gauss = exp(-r2 / denom) * edge;

  vec3 col = gl_Color.rgb;
  float mean_c = (col.r + col.g + col.b) * 0.33333333;
  col = clamp(vec3(mean_c) + (col - vec3(mean_c)) * chroma_boost, 0.0, 1.0);
  col = pow(col, vec3(1.12));

  gl_FragColor = vec4(col * (energy_gain * gauss), 1.0);
}
