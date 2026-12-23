//! Rays through the voxels: pictures without a mesh, and how much light reaches a place.

use crate::tree::*;
use glam::{Mat3, Vec3};
use rayon::prelude::*;

impl Tree {
    /// How far along a ray the surface is. `rough` takes longer steps, enough for shadows.
    pub fn ray(&self, start: Vec3, way: Vec3, reach: f32, relief: bool, rough: bool) -> Option<f32> {
        let to_grid = 1.0 / UNIT;
        let back = way.map(|w| if w.abs() < 1e-9 { 1e9 } else { 1.0 / w });
        // Skip to the space of the model.
        let (a, b) = ((-BOUND - start) * back, (BOUND - start) * back);
        let mut t = a.min(b).max_element().max(0.0);
        let end = a.max(b).min_element().min(reach) - 1e-4;
        let (mut before, mut last) = (FAR, t);
        while t < end {
            let q = (start + way * t + BOUND) * to_grid;
            let found = self.locate(q.as_ivec3());
            if found.value == INSIDE {
                return Some(t);
            }
            let width = (8 * scale(found.level)) as f32;
            let low = (q / width).floor() * width;
            let exit = ((low - q) * back).max((low + width - q) * back).min_element() * UNIT;
            let exit = exit.max(0.0) + UNIT * 0.05;
            if found.value < 0 {
                // Cross the empty box in one step.
                (last, before) = (t, FAR);
                t += exit;
                continue;
            }
            let brick = self.brick(found.value);
            let d = self.spot_at(q).map_or(FAR, |s| s.field(relief));
            if d < 0.0 {
                if rough {
                    return Some(t);
                }
                let (mut a, mut b, mut da, mut db) = (last, t, before, d);
                for _ in 0..5 {
                    let m = a + (b - a) * (da / (da - db)).clamp(0.05, 0.95);
                    let dm = self.field(start + way * m, relief);
                    if dm < 0.0 {
                        (b, db) = (m, dm);
                    } else {
                        (a, da) = (m, dm);
                    }
                }
                return Some((a + b) / 2.0);
            }
            (last, before) = (t, d);
            let cell = cell_size(brick.level);
            // A brick does not know about surfaces in other boxes: never step beyond it.
            t += if rough { d.max(cell) } else { (0.75 * d).max(0.35 * cell) }.min(exit);
        }
        None
    }

    pub fn color(&self, p: Vec3) -> Vec3 {
        let Ok(spot) = self.spot(p) else { return Vec3::ZERO };
        let rgb = spot.rgb();
        match &self.paint {
            Some(paint) => {
                let edit = spot.share(&spot.brick.edit);
                if edit > 0.99 {
                    rgb
                } else {
                    let old = paint.color(p);
                    old + (rgb - old) * edit
                }
            }
            None => rgb,
        }
    }

    /// How open a place is to the light from all around: 0 hidden, 1 free.
    pub fn openness(&self, p: Vec3, normal: Vec3, ways: &[Vec3]) -> f32 {
        // Just above the surface with its relief, so that narrow grooves count too.
        let level = self.locate(((p + BOUND) / UNIT).as_ivec3()).level.min(LEVELS - 1);
        let relief = self.field(p, false) - self.field(p, true);
        let start = p + normal * (relief + cell_size(level));
        let (mut light, mut total) = (0.0, 1e-6);
        for &way in ways {
            let cos = way.dot(normal);
            if cos > 0.15 {
                total += cos;
                if self.ray(start, way, 1.0, true, true).is_none() {
                    light += cos;
                }
            }
        }
        light / total
    }

    /// An orthographic picture. `axes` are right, up and toward the viewer.
    pub fn picture(&self, center: Vec3, axes: Mat3, span: f32, size: usize, clay: bool) -> Vec<u8> {
        let (right, up, toward) = (axes.x_axis, axes.y_axis, axes.z_axis);
        let key_way = right * -0.55 + up * 0.6 + toward * 0.58;
        let rim_way = right * 0.8 + up * 0.1 - toward * 0.2;
        let mut image = vec![60u8; size * size * 3];
        image.par_chunks_mut(size * 3).enumerate().for_each(|(y, row)| {
            for (x, pixel) in row.chunks_mut(3).enumerate() {
                let (a, b) = ((x as f32 - size as f32 / 2.0), (size as f32 / 2.0 - y as f32));
                let start = center + (right * a + up * b) * (span / size as f32) + toward * 3.0;
                let Some(t) = self.ray(start, -toward, 10.0, true, false) else { continue };
                let p = start - toward * t;
                let n = self.slope(p, true).normalize_or(toward);
                let (key, rim) = (n.dot(key_way).clamp(0.0, 1.0), n.dot(rim_way).clamp(0.0, 1.0));
                let color = if clay {
                    Vec3::splat(50.0 + 175.0 * key + 40.0 * rim)
                } else {
                    self.color(p) * 255.0 * (0.55 + 0.5 * key + 0.1 * rim)
                };
                for k in 0..3 {
                    pixel[k] = color[k].clamp(0.0, 255.0) as u8;
                }
            }
        });
        image
    }
}

/// Directions spread evenly on a sphere.
pub fn directions(count: usize) -> Vec<Vec3> {
    (0..count)
        .map(|k| {
            let k = k as f32 + 0.5;
            let up = 1.0 - 2.0 * k / count as f32;
            let turn = k * std::f32::consts::PI * (1.0 + 5f32.sqrt());
            let flat = (1.0 - up * up).sqrt();
            Vec3::new(flat * turn.cos(), up, flat * turn.sin())
        })
        .collect()
}
