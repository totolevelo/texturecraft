//! Stroke normal tilt: every stroke paints the normal channel with its own tilt, so each stroke
//! catches the light on its own, like the facets of a real brush stroke.

use std::f32::consts::TAU;

use texturecraft_texel::noise::pcg3d;

/// Largest tilt a stroke can get from the surface's normal (degrees); real brush strokes stay well
/// under it, and steeper normals graze the surface and lose their highlight in most views
pub const MAX_STROKE_NORMAL_TILT_DEGREES: f32 = 45.0;

/// Smallest share of the chosen tilt a stroke gets, so every stroke turns about as much as asked
const MIN_TILT_SHARE: f32 = 0.5;

/// Random channels of a stroke's tilt (each draws its own number from the stroke's seed)
const TILT_AZIMUTH: u32 = 1;
const TILT_AMOUNT: u32 = 2;

/// Salt that keeps the stroke draws apart from the stamp jitter draws of the same seed
const STROKE_SALT: u32 = 0x7117;

fn rand01(seed: u32, channel: u32) -> f32 {
    pcg3d(seed, channel, STROKE_SALT)[0] as f32 / u32::MAX as f32
}

/// The normal channel value `encoded` (a tangent-space normal stored 0..1, flat = 0.5, 0.5, 1)
/// turned by half to all of `max_tilt_degrees` in a direction drawn from `seed`: one draw per
/// stroke, so the whole stroke shares it. No tilt returns `encoded` unchanged.
pub fn tilt_normal(encoded: [f32; 3], max_tilt_degrees: f32, seed: u32) -> [f32; 3] {
    let max_tilt = max_tilt_degrees.clamp(0.0, MAX_STROKE_NORMAL_TILT_DEGREES).to_radians();
    if max_tilt.is_nan() || max_tilt <= 0.0 {
        return encoded;
    }

    let Some(normal) = normalized(encoded.map(|v| v * 2.0 - 1.0)) else { return encoded };

    // An orthonormal frame around the painted normal
    let helper = if normal[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let Some(tangent) = normalized(cross(helper, normal)) else { return encoded };
    let bitangent = cross(normal, tangent);

    // Every stroke turns by at least half the chosen tilt: none stays flat, none lies down
    let azimuth = rand01(seed, TILT_AZIMUTH) * TAU;
    let tilt = max_tilt * (MIN_TILT_SHARE + (1.0 - MIN_TILT_SHARE) * rand01(seed, TILT_AMOUNT));
    let (sin_tilt, cos_tilt) = tilt.sin_cos();
    let (sin_azimuth, cos_azimuth) = azimuth.sin_cos();
    let mut turned = [0.0; 3];
    for axis in 0..3 {
        turned[axis] = normal[axis] * cos_tilt + (tangent[axis] * cos_azimuth + bitangent[axis] * sin_azimuth) * sin_tilt;
    }

    // A tangent-space normal never points into the surface
    turned[2] = turned[2].max(0.0);
    let Some(turned) = normalized(turned) else { return encoded };

    turned.map(|v| v * 0.5 + 0.5)
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalized(v: [f32; 3]) -> Option<[f32; 3]> {
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (length.is_finite() && length > f32::EPSILON).then(|| v.map(|c| c / length))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLAT: [f32; 3] = [0.5, 0.5, 1.0];

    fn decoded(encoded: [f32; 3]) -> [f32; 3] {
        encoded.map(|v| v * 2.0 - 1.0)
    }

    fn angle_between_degrees(a: [f32; 3], b: [f32; 3]) -> f32 {
        let dot: f32 = (0..3).map(|i| a[i] * b[i]).sum();
        dot.clamp(-1.0, 1.0).acos().to_degrees()
    }

    #[test]
    fn no_tilt_keeps_the_painted_normal() {
        assert_eq!(tilt_normal(FLAT, 0.0, 7), FLAT);
        assert_eq!(tilt_normal(FLAT, f32::NAN, 7), FLAT);
    }

    #[test]
    fn a_tilted_normal_stays_a_unit_normal_within_the_tilt() {
        for seed in 0..200 {
            let tilted = decoded(tilt_normal(FLAT, 30.0, seed));
            let length: f32 = tilted.iter().map(|c| c * c).sum::<f32>().sqrt();

            assert!((length - 1.0).abs() < 1e-3, "unit length");
            assert!(tilted[2] > 0.0, "out of the surface");
            assert!(angle_between_degrees(tilted, [0.0, 0.0, 1.0]) <= 30.0 + 1e-2, "inside the tilt");
        }
    }

    #[test]
    fn every_stroke_turns_by_at_least_half_the_tilt() {
        for seed in 0..200 {
            let angle = angle_between_degrees(decoded(tilt_normal(FLAT, 30.0, seed)), [0.0, 0.0, 1.0]);

            assert!(angle >= 15.0 - 1e-2, "seed {seed} turned only {angle} degrees");
        }
    }

    #[test]
    fn a_tilt_past_the_largest_is_capped() {
        for seed in 0..200 {
            let angle = angle_between_degrees(decoded(tilt_normal(FLAT, 90.0, seed)), [0.0, 0.0, 1.0]);

            assert!(angle <= MAX_STROKE_NORMAL_TILT_DEGREES + 1e-2);
        }
    }

    #[test]
    fn strokes_with_different_seeds_get_different_normals() {
        let first = tilt_normal(FLAT, 30.0, 1);
        let second = tilt_normal(FLAT, 30.0, 2);

        assert_ne!(first, second);
        assert_eq!(first, tilt_normal(FLAT, 30.0, 1), "a seed always gives the same tilt");
    }

    #[test]
    fn a_larger_tilt_turns_the_normals_further_on_average() {
        let mean_angle = |max: f32| (0..200).map(|seed| angle_between_degrees(decoded(tilt_normal(FLAT, max, seed)), [0.0, 0.0, 1.0])).sum::<f32>() / 200.0;

        assert!(mean_angle(40.0) > mean_angle(10.0));
    }

    #[test]
    fn a_painted_slope_is_tilted_around_itself() {
        let slope = [0.8, 0.5, 0.9];
        let painted = decoded(slope);

        for seed in 0..50 {
            let tilted = decoded(tilt_normal(slope, 20.0, seed));
            let painted_length: f32 = painted.iter().map(|c| c * c).sum::<f32>().sqrt();
            let painted_unit = painted.map(|c| c / painted_length);

            assert!(angle_between_degrees(tilted, painted_unit) <= 20.0 + 1e-2);
        }
    }
}
