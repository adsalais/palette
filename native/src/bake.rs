//! Textures for a light mesh, read straight from the voxels.

use crate::trace::directions;
use crate::tree::*;
use glam::{Vec2, Vec3};
use rayon::prelude::*;

/// How far a light mesh may be from the voxels that `onto` finds.
pub const REACH: f32 = 0.012;

pub struct Light<'a> {
    pub points: &'a [Vec3],
    pub normals: &'a [Vec3],
    pub tangents: &'a [Vec3],
    pub uv: &'a [Vec2],
    pub faces: &'a [[u32; 3]],
}

const EMPTY: u32 = u32::MAX;

impl Light<'_> {
    /// The triangle at each texel center.
    fn owners(&self, size: usize) -> Vec<u32> {
        let mut owner = vec![EMPTY; size * size];
        for (i, f) in self.faces.iter().enumerate() {
            let t = f.map(|v| self.uv[v as usize] * size as f32 - 0.5);
            let low = t[0].min(t[1]).min(t[2]).ceil().max(Vec2::ZERO).as_uvec2();
            let high = t[0].max(t[1]).max(t[2]).floor().min(Vec2::splat(size as f32 - 1.0));
            if high.x < 0.0 || high.y < 0.0 {
                continue;
            }
            for y in low.y..=high.y as u32 {
                for x in low.x..=high.x as u32 {
                    let w = weights(Vec2::new(x as f32, y as f32), t);
                    if w.min_element() >= -1e-4 {
                        owner[y as usize * size + x as usize] = i as u32;
                    }
                }
            }
        }
        owner
    }

    fn spot(&self, face: u32, x: usize, y: usize, size: usize) -> ([usize; 3], Vec3) {
        let f = self.faces[face as usize].map(|v| v as usize);
        let t = f.map(|v| self.uv[v] * size as f32 - 0.5);
        (f, weights(Vec2::new(x as f32, y as f32), t))
    }
}

fn weights(p: Vec2, [a, b, c]: [Vec2; 3]) -> Vec3 {
    let (u, v, d) = (b - a, c - a, p - a);
    let area = u.perp_dot(v);
    if area == 0.0 {
        return Vec3::splat(-1.0);
    }
    let (s, t) = (d.perp_dot(v) / area, u.perp_dot(d) / area);
    Vec3::new(1.0 - s - t, s, t)
}

fn mix(v: &[Vec3], f: [usize; 3], w: Vec3) -> Vec3 {
    v[f[0]] * w.x + v[f[1]] * w.y + v[f[2]] * w.z
}

/// For each texel without a triangle, the nearest one that has one.
fn sources(owner: &[u32], size: usize) -> Vec<u32> {
    let mut from: Vec<u32> =
        (0..owner.len() as u32).map(|i| if owner[i as usize] == EMPTY { EMPTY } else { i }).collect();
    let far = |from: u32, x: i64, y: i64| {
        if from == EMPTY {
            return i64::MAX;
        }
        let (a, b) = (from as i64 % size as i64 - x, from as i64 / size as i64 - y);
        a * a + b * b
    };
    let n = size as i64;
    let mut sweep = |ys: &mut dyn Iterator<Item = i64>, up: i64| {
        for y in ys {
            for (xs, side) in [((0..n).collect::<Vec<_>>(), -1), ((0..n).rev().collect(), 1)] {
                for x in xs {
                    let i = (y * n + x) as usize;
                    if owner[i] != EMPTY {
                        continue;
                    }
                    let mut best = (far(from[i], x, y), from[i]);
                    for (a, b) in [(side, 0), (0, up), (-1, up), (1, up)] {
                        let (u, v) = (x + a, y + b);
                        if u >= 0 && u < n && v >= 0 && v < n {
                            let other = from[(v * n + u) as usize];
                            let d = far(other, x, y);
                            if d < best.0 {
                                best = (d, other);
                            }
                        }
                    }
                    from[i] = best.1;
                }
            }
        }
    };
    sweep(&mut (0..n), -1);
    sweep(&mut (0..n).rev(), 1);
    from
}

impl Tree {
    /// The surface nearest to a place on the light mesh, along its normal.
    ///
    /// Beyond the usual `REACH` it is the outermost one. A coarse mesh has lost the parts that lay on the
    /// surface, like straps and locks of hair, and they must cover what is below them in the textures.
    pub fn onto(&self, p: Vec3, normal: Vec3, reach: f32) -> Vec3 {
        let step = reach / 24.0;
        if reach <= REACH {
            // The usual case: the distance leads there in a few steps.
            let here = self.field(p, false);
            let mut q = p;
            for _ in 0..6 {
                let d = self.field(q, false);
                if d.abs() < 2e-5 {
                    break;
                }
                q -= self.slope(q, false).normalize_or(normal) * d;
            }
            if self.field(q, false).abs() < 3e-4
                && q.distance(p) < here.abs() * 1.5 + 1e-3
                && self.slope(q, false).dot(normal) > 0.0
            {
                return q;
            }
        }
        // Thin parts have another side close by: look for the one that faces the same way.
        let mut best: Option<f32> = None;
        let mut before = self.field(p - normal * reach, false);
        for k in -23..=24 {
            let s = k as f32 * step;
            let d = self.field(p + normal * s, false);
            if before < 0.0 && d >= 0.0 {
                let at = s - step * d / (d - before);
                if reach > REACH || best.is_none_or(|b| at.abs() < b.abs()) {
                    best = Some(at);
                }
            }
            before = d;
        }
        best.map_or(p, |s| p + normal * s)
    }

    /// Color and normal map of `size`, and occlusion, roughness and metalness of half that.
    pub fn maps(&self, light: &Light, size: usize, reach: f32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut owner = light.owners(size);
        let mut rgb = vec![[0u8; 3]; size * size];
        let mut bumps = vec![[128u8, 128, 255]; size * size];
        let rows = rgb.par_chunks_mut(size).zip(bumps.par_chunks_mut(size)).zip(owner.par_chunks_mut(size));
        rows.enumerate().for_each(|(y, ((rgb, bumps), owner))| {
            for x in 0..size {
                let face = owner[x];
                if face == EMPTY {
                    continue;
                }
                let (f, w) = light.spot(face, x, y, size);
                let n = mix(light.normals, f, w).normalize_or(Vec3::Z);
                let p = self.onto(mix(light.points, f, w), n, reach);
                if self.spot(p).is_err() {
                    // No surface here, as where a coarse mesh spans a gap. Take what is beside it.
                    owner[x] = EMPTY;
                    continue;
                }
                rgb[x] = (self.color(p) * 255.0).to_array().map(|v| v.round().clamp(0.0, 255.0) as u8);
                let mut fine = self.slope(p, true).normalize_or(n);
                if fine.dot(n) < 0.0 {
                    fine = n;
                }
                let t = mix(light.tangents, f, w);
                let t = (t - n * n.dot(t)).normalize_or(n.any_orthonormal_vector());
                bumps[x] = [t.dot(fine), n.cross(t).dot(fine), n.dot(fine)]
                    .map(|v| (127.5 * (1.0 + v)).round().clamp(0.0, 255.0) as u8);
            }
        });
        let from = sources(&owner, size);
        // Extend every chart into its margin, so that filtering never mixes in the background.
        let spread = |image: Vec<[u8; 3]>, from: &[u32]| -> Vec<u8> {
            from.par_iter()
                .enumerate()
                .flat_map_iter(|(i, &s)| image[if s == EMPTY { i } else { s as usize }])
                .collect()
        };
        let (rgb, bumps) = (spread(rgb, &from), spread(bumps, &from));
        let half = size / 2;
        let mut owner = light.owners(half);
        let ways = directions(96);
        let mut orm = vec![[255u8, 204, 0]; half * half];
        orm.par_chunks_mut(half).zip(owner.par_chunks_mut(half)).enumerate().for_each(|(y, (row, owner))| {
            for (x, texel) in row.iter_mut().enumerate() {
                let face = owner[x];
                if face == EMPTY {
                    continue;
                }
                let (f, w) = light.spot(face, x, y, half);
                let n = mix(light.normals, f, w).normalize_or(Vec3::Z);
                let p = self.onto(mix(light.points, f, w), n, reach);
                let Ok(spot) = self.spot(p) else {
                    owner[x] = EMPTY;
                    continue;
                };
                let up = self.slope(p, false).normalize_or(n);
                let open = self.openness(p, if up.dot(n) > 0.0 { up } else { n }, &ways);
                let (rough, metal) = (spot.share(&spot.brick.rough), spot.share(&spot.brick.metal));
                *texel = [open, rough, metal].map(|v| (v * 255.0).round() as u8);
            }
        });
        let from = sources(&owner, half);
        (rgb, bumps, spread(orm, &from))
    }
}
