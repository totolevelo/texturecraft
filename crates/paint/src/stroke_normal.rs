//! Stroke normal tilt: every stroke paints the normal channel with its own tilt, so each stroke
//! catches the light on its own, like the facets of a real brush stroke. Normal flatten turns a
//! stroke into one flat facet: every texel of the stroke gets the same world direction instead of
//! a direction that follows the surface's curve.

use std::collections::BTreeSet;
use std::f32::consts::TAU;
use std::sync::Arc;

use rayon::prelude::*;
use texturecraft_geom::glam::{Vec3, Vec4};
use texturecraft_geom::{Mesh, UvGBuffer};
use texturecraft_texel::noise::pcg3d;
use texturecraft_texel::{TILE, TILE_AREA, TileImage, from_u16, to_u16};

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

/// A tangent-space frame in world space, built as the viewport shades: the tangent made orthogonal
/// to the normal, the bitangent from the tangent's handedness
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TangentFrame {
    tangent: Vec3,
    bitangent: Vec3,
    normal: Vec3,
}

impl TangentFrame {
    /// The frame of a surface point with shading normal `normal` and MikkTSpace `tangent`
    /// (handedness in `w`); None when they are degenerate
    pub fn new(normal: Vec3, tangent: Vec4) -> Option<Self> {
        let normal = normal.try_normalize()?;
        let direction = tangent.truncate();
        let along = (direction - normal * normal.dot(direction)).try_normalize()?;
        let handedness = if tangent.w < 0.0 { -1.0 } else { 1.0 };
        Some(Self { tangent: along, bitangent: normal.cross(along) * handedness, normal })
    }

    fn to_world(self, local: Vec3) -> Vec3 {
        self.tangent * local.x + self.bitangent * local.y + self.normal * local.z
    }

    fn to_local(self, world: Vec3) -> Vec3 {
        Vec3::new(world.dot(self.tangent), world.dot(self.bitangent), world.dot(self.normal))
    }
}

/// The normal channel value `encoded` of a stroke whose frame is `stroke`, seen from a texel whose
/// frame is `texel`, flattened by `amount` (0..1): at 1 the texel keeps the stroke's world
/// direction (one flat facet), at 0 it follows the surface (`encoded` unchanged)
pub fn flatten_normal(encoded: [f32; 3], stroke: TangentFrame, texel: TangentFrame, amount: f32) -> [f32; 3] {
    let amount = amount.clamp(0.0, 1.0);
    if amount.is_nan() || amount <= 0.0 {
        return encoded;
    }

    let Some(painted) = Vec3::from(encoded.map(|v| v * 2.0 - 1.0)).try_normalize() else { return encoded };
    let mut flat = texel.to_local(stroke.to_world(painted));

    // A tangent-space normal never points into the surface
    flat.z = flat.z.max(0.0);
    let Some(flat) = flat.try_normalize() else { return encoded };
    let Some(mixed) = painted.lerp(flat, amount).try_normalize() else { return encoded };

    (mixed * 0.5 + 0.5).to_array()
}

/// The texel `index` of tile `(tile_x, tile_y)` as a G-buffer index
fn gbuffer_index(gbuffer: &UvGBuffer, (tile_x, tile_y): (u32, u32), index: usize) -> usize {
    let (x, y) = (tile_x * TILE + index as u32 % TILE, tile_y * TILE + index as u32 / TILE);
    y as usize * gbuffer.width as usize + x as usize
}

/// The frame of a whole stroke: the surface frames under its texels, averaged by the stroke's
/// `alpha` over `tiles`. None when the stroke covers no surface.
pub fn stroke_frame(gbuffer: &UvGBuffer, mesh: &Mesh, alpha: &TileImage, tiles: &BTreeSet<(u32, u32)>) -> Option<TangentFrame> {
    let (normal, tangent, handedness) = tiles
        .par_iter()
        .filter_map(|&tile| Some((tile, alpha.tile(tile.0, tile.1)?)))
        .map(|(tile, weights)| {
            let mut sums = (Vec3::ZERO, Vec3::ZERO, 0.0_f32);
            for (index, &weight) in weights.iter().enumerate().take(TILE_AREA) {
                let weight = from_u16(weight);
                if weight <= 0.0 {
                    continue;
                }

                let Some(surface) = gbuffer.surface(mesh, gbuffer_index(gbuffer, tile, index)) else { continue };
                sums.0 += surface.nrm * weight;
                sums.1 += surface.tangent.truncate() * weight;
                sums.2 += surface.tangent.w.signum() * weight;
            }
            sums
        })
        .reduce(|| (Vec3::ZERO, Vec3::ZERO, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

    TangentFrame::new(normal, tangent.extend(handedness))
}

/// The normal channel value `encoded` of a stroke, flattened by `amount` (0..1) on every texel
/// of `tiles`: an image of straight values (3 per texel) that a commit carries in place of
/// `encoded`. None when the stroke covers no surface.
pub fn flattened_normals(
    gbuffer: &UvGBuffer,
    mesh: &Mesh,
    alpha: &TileImage,
    tiles: &BTreeSet<(u32, u32)>,
    encoded: [f32; 3],
    amount: f32,
) -> Option<TileImage> {
    let stroke = stroke_frame(gbuffer, mesh, alpha, tiles)?;
    let fallback = encoded.map(to_u16);
    let flattened: Vec<((u32, u32), Vec<u16>)> = tiles
        .par_iter()
        .map(|&tile| {
            let mut data = fallback.repeat(TILE_AREA);
            for (index, texel) in data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let Some(surface) = gbuffer.surface(mesh, gbuffer_index(gbuffer, tile, index)) else { continue };
                let Some(frame) = TangentFrame::new(surface.nrm, surface.tangent) else { continue };
                texel.copy_from_slice(&flatten_normal(encoded, stroke, frame, amount).map(to_u16));
            }
            (tile, data)
        })
        .collect();

    let mut image = TileImage::new(alpha.width(), alpha.height(), 3);
    for ((tile_x, tile_y), data) in flattened {
        image.set_tile(tile_x, tile_y, Some(Arc::new(data)));
    }
    Some(image)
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

    fn frame(normal: Vec3) -> TangentFrame {
        TangentFrame::new(normal, normal.any_orthonormal_vector().extend(1.0)).unwrap()
    }

    #[test]
    fn no_flatten_keeps_the_painted_normal() {
        let stroke = frame(Vec3::Z);
        let texel = frame(Vec3::new(0.3, 0.0, 1.0));

        assert_eq!(flatten_normal([0.6, 0.5, 0.9], stroke, texel, 0.0), [0.6, 0.5, 0.9]);
    }

    #[test]
    fn a_full_flatten_gives_every_texel_the_stroke_direction() {
        let stroke = frame(Vec3::Y);
        let painted = [0.7, 0.45, 0.9];
        let world = stroke.to_world(Vec3::from(decoded(painted)).normalize());

        for normal in [Vec3::new(0.2, 1.0, 0.1), Vec3::new(-0.3, 1.0, 0.2), Vec3::new(0.0, 1.0, -0.4)] {
            let texel = frame(normal);
            let local = Vec3::from(decoded(flatten_normal(painted, stroke, texel, 1.0)));

            assert!(texel.to_world(local).angle_between(world).to_degrees() < 0.5, "texel {normal} keeps the world direction");
        }
    }

    #[test]
    fn a_flattened_normal_never_points_into_the_surface() {
        let stroke = frame(Vec3::Y);
        let texel = frame(Vec3::new(1.0, -0.2, 0.0));
        let flattened = decoded(flatten_normal(FLAT, stroke, texel, 1.0));

        assert!(flattened[2] >= 0.0);
        assert!((Vec3::from(flattened).length() - 1.0).abs() < 1e-2);
    }

    #[test]
    fn a_half_flatten_lies_between_the_surface_and_the_facet() {
        let stroke = frame(Vec3::Y);
        let texel = frame(Vec3::new(0.5, 1.0, 0.0));
        let angle = |amount| Vec3::from(decoded(flatten_normal(FLAT, stroke, texel, amount))).angle_between(Vec3::Z);

        assert!(angle(0.0) < angle(0.5) && angle(0.5) < angle(1.0));
    }

    #[test]
    fn a_flattened_stroke_on_a_sphere_shares_one_world_direction() {
        let mesh = texturecraft_geom::primitives::sphere(1.0, 48, 24);
        let gbuffer = UvGBuffer::new(&mesh, 0, 256, 256);

        // A stroke over a 64-texel square of the UV layout
        let mut alpha = TileImage::new(256, 256, 1);
        let tiles: BTreeSet<_> = [(1, 1)].into_iter().collect();
        alpha.set_tile(1, 1, Some(Arc::new(vec![to_u16(1.0); TILE_AREA])));

        let stroke = stroke_frame(&gbuffer, &mesh, &alpha, &tiles).expect("the stroke covers the sphere");
        let image = flattened_normals(&gbuffer, &mesh, &alpha, &tiles, FLAT, 1.0).expect("flattened");
        let data = image.tile(1, 1).expect("the stroke's tile");

        let mut checked = 0;
        for index in (0..TILE_AREA).step_by(97) {
            let Some(surface) = gbuffer.surface(&mesh, gbuffer_index(&gbuffer, (1, 1), index)) else { continue };
            let texel = TangentFrame::new(surface.nrm, surface.tangent).unwrap();
            let local = Vec3::from([0, 1, 2].map(|component| from_u16(data[index * 3 + component]) * 2.0 - 1.0));

            assert!(texel.to_world(local).angle_between(stroke.normal).to_degrees() < 1.0);
            checked += 1;
        }
        assert!(checked > 10, "the stroke's texels lie on the sphere");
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
