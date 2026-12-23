//! Everything that changes the voxels.

use crate::shape::{Solid, Value};
use crate::tree::*;
use glam::{IVec3, Vec3};
use pyo3::PyResult;
use rayon::prelude::*;

/// A color for each sample or one for all of them, 0-255.
pub enum Color<'a> {
    One([f32; 3]),
    Each(&'a [f32]),
}

#[derive(Clone, Copy, Default)]
pub struct Material {
    pub metal: Option<f32>,
    pub rough: Option<f32>,
}

fn toward(old: u8, new: f32, share: f32) -> u8 {
    let old = old as f32;
    (old + share * (new - old)).round().clamp(0.0, 255.0) as u8
}

pub fn cover(b: &mut Brick, share: &[f32], color: Option<&dyn Fn(usize) -> [f32; 3]>, material: Material) {
    if share.iter().all(|s| *s == 0.0) {
        return;
    }
    if let Some(color) = color {
        b.rgb.change(|i, old| {
            let new = color(i);
            std::array::from_fn(|k| toward(old[k], new[k], share[i]))
        });
        b.edit.change(|i, old| toward(old, 255.0, share[i]));
    }
    if let Some(metal) = material.metal {
        b.metal.change(|i, old| toward(old, 255.0 * metal, share[i]));
    }
    if let Some(rough) = material.rough {
        b.rough.change(|i, old| toward(old, 255.0 * rough, share[i]));
    }
}

fn values(solid: &Solid, points: &[Vec3]) -> PyResult<Vec<Value>> {
    if solid.is_custom() {
        // One Python call for all of them.
        return solid.eval(points);
    }
    points.par_chunks(729).map(|p| solid.eval(p)).collect::<PyResult<Vec<_>>>().map(|v| v.concat())
}

impl Tree {
    /// Give the border of a solid bricks of at least `level`. `fill` is for the boxes deep inside it.
    pub fn ensure(&mut self, solid: &Solid, level: i32, fill: Option<i32>) -> PyResult<()> {
        let size = 2.0 * BOUND / TOP as f32;
        let side = |v: Vec3, by: f32| {
            ((v + BOUND) / size + by).floor().clamp(Vec3::ZERO, Vec3::splat(TOP as f32 - 1.0)).as_ivec3()
        };
        let (low, high) = (side(solid.low, -0.5), side(solid.high, 0.5));
        let (mut boxes, mut new) = (vec![], vec![]);
        for x in low.x..=high.x {
            for y in low.y..=high.y {
                for z in low.z..=high.z {
                    let at = IVec3::new(x, y, z);
                    boxes.push((Self::top(at), at));
                }
            }
        }
        for depth in 0..LEVELS {
            let width = size / (1 << depth) as f32;
            let radius = width * 0.87;
            let centers: Vec<Vec3> = boxes.iter().map(|b| (b.1.as_vec3() + 0.5) * width - BOUND).collect();
            let far = values(solid, &centers)?;
            let (mut split, mut next) = (vec![], vec![]);
            for (&(node, at), &(d, _)) in boxes.iter().zip(&far) {
                let value = self.nodes[node];
                let near = d.abs() < radius * 1.3 + 3.0 * width / 8.0;
                match fill {
                    Some(fill) => {
                        // Not the ones near the border: they get bricks, which must keep the true distance.
                        if d < -radius && !near && value < 0 && value > SPLIT {
                            self.nodes[node] = fill;
                        }
                        // Uniform boxes may hide in one that was split.
                        if !near && !(d < 0.0 && value <= SPLIT) {
                            continue;
                        }
                    }
                    None => {
                        if d >= radius * 1.1 || value == OUTSIDE || value == INSIDE {
                            continue;
                        }
                    }
                }
                if value > SPLIT && depth < level {
                    split.push((node, at));
                } else if value > SPLIT {
                    // Finer boxes may exist already: go on until all of them have bricks.
                    if value < 0 {
                        let d = if value == INSIDE { -FAR } else { FAR };
                        self.insert(node, Brick::new(at, depth, d));
                        new.push(self.nodes[node] as u32);
                    }
                    continue;
                }
                next.push((node, at));
            }
            self.split(&split, depth);
            boxes = next
                .iter()
                .flat_map(|&(node, at)| {
                    let first = (SPLIT - self.nodes[node]) as usize;
                    (0..8).map(move |o| (first + o, at * 2 + octant(o)))
                })
                .collect();
            if boxes.is_empty() {
                break;
            }
        }
        self.tint(&new);
        Ok(())
    }

    /// Start bricks with the colors of the paint, so that brushes can build on them.
    pub fn tint(&mut self, slots: &[u32]) {
        let Some(paint) = self.paint.clone() else { return };
        self.each(slots, |_, b| {
            // Far from the surface the corners are enough. Finding the nearest paint is slow there.
            let look = |i: usize| paint.color(b.point(i)) * 255.0;
            let ends: [Vec3; 8] = std::array::from_fn(|o| look(index_of(octant(o) * 8)));
            b.rgb = Layer::from(std::array::from_fn(|i| {
                let color = if unpack(b.dist[i]).abs() < 4.0 * cell_size(0) {
                    look(i)
                } else {
                    let f = corner(i).as_vec3() / 8.0;
                    let along = |o: usize| ends[o].lerp(ends[o + 1], f.x);
                    along(0).lerp(along(2), f.y).lerp(along(4).lerp(along(6), f.y), f.z)
                };
                color.to_array().map(|v| v.round() as u8)
            }));
        });
    }

    /// Which bricks a solid can change.
    pub fn touched(&self, solid: &Solid, blend: f32) -> PyResult<Vec<u32>> {
        let margin = blend + 4.0 * cell_size(0);
        let slots = self.reached(solid.low - margin, solid.high + margin);
        let centers: Vec<Vec3> =
            slots.iter().map(|&s| self.brick(s as i32)).map(|b| b.low() + b.width() / 2.0).collect();
        let far = values(solid, &centers)?;
        Ok(slots
            .into_iter()
            .zip(far)
            .filter(|&(s, (d, _))| d < self.brick(s as i32).width() * 1.2 + margin)
            .map(|(s, _)| s)
            .collect())
    }

    /// Join a solid (`sign` 1) or take it away (-1). With `keep`, gives how much of each sample is new, and
    /// its shade.
    #[allow(clippy::too_many_arguments)]
    pub fn combine(
        &mut self,
        solid: &Solid,
        slots: &[u32],
        blend: f32,
        sign: f32,
        paint: Option<([f32; 3], Option<[f32; 3]>, Material)>,
        keep: bool,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        let known = if solid.is_custom() {
            let points: Vec<Vec3> = slots
                .iter()
                .flat_map(|&s| (0..COUNT).map(move |i| (s, i)))
                .map(|(s, i)| self.brick(s as i32).point(i))
                .collect();
            Some(solid.eval(&points)?)
        } else {
            None
        };
        let done = self.each(slots, |n, b| -> PyResult<(Vec<f32>, Vec<f32>)> {
            let own;
            let new: &[Value] = match &known {
                Some(all) => &all[n * COUNT..(n + 1) * COUNT],
                None => {
                    let points: Vec<Vec3> = (0..COUNT).map(|i| b.point(i)).collect();
                    own = solid.eval(&points)?;
                    &own
                }
            };
            let width = cell_size(b.level);
            let mut share = vec![0.0; COUNT];
            for i in 0..COUNT {
                let (old, d) = (unpack(b.dist[i]) * sign, new[i].0);
                let result = if blend > 0.0 {
                    let h = (0.5 + 0.5 * (old - d) / blend).clamp(0.0, 1.0);
                    share[i] = h;
                    old + h * (d - old) - blend * h * (1.0 - h)
                } else {
                    share[i] = (0.5 + (old - d) / width).clamp(0.0, 1.0);
                    old.min(d)
                };
                b.dist[i] = pack(result * sign);
            }
            // A new solid starts smooth.
            if !matches!(b.relief, Layer::One(0)) {
                b.relief.change(|i, r| (r as f32 * (1.0 - share[i])).round() as i16);
            }
            if let Some((rgb, dark, material)) = &paint {
                let dark = dark.unwrap_or(*rgb);
                let color = |i: usize| std::array::from_fn(|k| rgb[k] + new[i].1 * (dark[k] - rgb[k]));
                cover(b, &share, Some(&color), *material);
            }
            Ok(if keep { (share, new.iter().map(|v| v.1).collect()) } else { (vec![], vec![]) })
        });
        let (mut shares, mut shades) = (vec![], vec![]);
        for one in done {
            let (a, b) = one?;
            shares.extend(a);
            shades.extend(b);
        }
        Ok((shares, shades))
    }

    pub fn paint(&mut self, slots: &[u32], share: &[f32], color: Option<Color>, material: Material) {
        self.each(slots, |n, b| {
            let share = &share[n * COUNT..(n + 1) * COUNT];
            match &color {
                None => cover(b, share, None::<&dyn Fn(usize) -> [f32; 3]>, material),
                Some(Color::One(c)) => cover(b, share, Some(&|_| *c), material),
                Some(Color::Each(all)) => {
                    let all = &all[n * COUNT * 3..(n + 1) * COUNT * 3];
                    cover(b, share, Some(&|i| [all[3 * i], all[3 * i + 1], all[3 * i + 2]]), material)
                }
            }
        });
    }

    pub fn swell(&mut self, slots: &[u32], height: &[f32], relief: bool) {
        self.each(slots, |n, b| {
            let height = &height[n * COUNT..(n + 1) * COUNT];
            if height.iter().all(|h| *h == 0.0) {
                return;
            }
            if relief {
                b.relief.change(|i, r| pack(unpack(r) + height[i]));
            } else {
                for (d, h) in b.dist.iter_mut().zip(height) {
                    *d = pack(unpack(*d) - h);
                }
            }
        });
    }

    /// How far inside a solid each sample is, fading out toward its border.
    pub fn within(&self, slots: &[u32], solid: &Solid) -> PyResult<Vec<f32>> {
        let one = |s: u32| -> PyResult<Vec<f32>> {
            let b = self.brick(s as i32);
            let points: Vec<Vec3> = (0..COUNT).map(|i| b.point(i)).collect();
            Ok(solid.eval(&points)?.iter().map(|v| (-v.0 / 0.006).clamp(0.0, 1.0)).collect())
        };
        slots.par_iter().map(|&s| one(s)).collect::<PyResult<Vec<_>>>().map(|v| v.concat())
    }

    pub fn smooth(&mut self, slots: &[u32], share: &[f32], rounds: usize) {
        let active: Vec<(u32, &[f32])> = slots
            .iter()
            .zip(share.chunks(COUNT))
            .filter(|(_, s)| s.iter().any(|v| *v > 0.0))
            .map(|(&s, v)| (s, v))
            .collect();
        let slots: Vec<u32> = active.iter().map(|a| a.0).collect();
        for _ in 0..rounds {
            let new: Vec<Box<[i16; COUNT]>> = active
                .par_iter()
                .map(|&(slot, share)| {
                    let b = self.brick(slot as i32);
                    let w = self.halo(b);
                    Box::new(std::array::from_fn(|i| {
                        if share[i] == 0.0 {
                            return b.dist[i];
                        }
                        let c = corner(i) + 1;
                        let k = ((c.x * 11 + c.y) * 11 + c.z) as usize;
                        let mean = (w[k - 121] + w[k + 121] + w[k - 11] + w[k + 11] + w[k - 1] + w[k + 1]) / 6.0;
                        pack(w[k] + share[i] * 0.8 * (mean - w[k]))
                    }))
                })
                .collect();
            self.each(&slots, |n, b| b.dist = *new[n]);
            self.join(&slots);
        }
    }

    /// Make the samples that bricks share equal: the finest brick decides. Where a coarse brick touches a fine
    /// one, the extra samples follow the coarse one, so that there are no steps.
    pub fn join(&mut self, slots: &[u32]) {
        self.settle(slots, None);
        for level in 1..LEVELS {
            let some: Vec<u32> = slots.iter().copied().filter(|&s| self.brick(s as i32).level == level).collect();
            self.settle(&some, Some(level));
        }
    }

    fn settle(&mut self, slots: &[u32], hanging: Option<i32>) {
        let changes: Vec<Vec<(u16, i16, i16)>> = slots
            .par_iter()
            .map(|&slot| {
                let b = self.brick(slot as i32);
                let (first, unit) = (b.first(), scale(b.level));
                let mut result = vec![];
                // What lies beyond each of the 26 sides, when it is one brick of the same size or no brick.
                let plain: Vec<Option<i32>> = (0..27)
                    .map(|k| {
                        let side = IVec3::new(k / 9 - 1, k / 3 % 3 - 1, k % 3 - 1);
                        let q = first + side * 8 * unit;
                        if q.cmplt(IVec3::ZERO).any() || q.cmpge(IVec3::splat(FINE)).any() {
                            return Some(OUTSIDE);
                        }
                        let f = self.locate(q);
                        (f.level == b.level || (f.level < b.level && f.value < 0)).then_some(f.value)
                    })
                    .collect();
                for i in 0..COUNT {
                    let c = corner(i);
                    let edge = [c.x, c.y, c.z].map(|v| {
                        if v == 0 {
                            -1
                        } else if v == 8 {
                            1
                        } else {
                            0
                        }
                    });
                    if edge == [0; 3] {
                        continue;
                    }
                    let q = first + c * unit;
                    let (mut best, mut low) = ((b.level, slot as i32), (b.level, IVec3::ZERO));
                    for o in 1..8 {
                        let step = octant(o);
                        if (0..3).any(|k| step[k] == 1 && edge[k] == 0) {
                            continue;
                        }
                        let side = step * IVec3::from_array(edge);
                        let known = plain[((side.x + 1) * 9 + (side.y + 1) * 3 + side.z + 1) as usize];
                        let (value, level, cell) = match known {
                            Some(v) => (v, b.level, IVec3::ZERO),
                            None => {
                                // The smallest cell next to q on that side. Inside, stay in this brick.
                                let cell = IVec3::from_array(std::array::from_fn(|k| match (step[k], edge[k]) {
                                    (1, -1) => q[k] - 1,
                                    (0, 1) => q[k] - 1,
                                    _ => q[k],
                                }));
                                if cell.cmplt(IVec3::ZERO).any() || cell.cmpge(IVec3::splat(FINE)).any() {
                                    continue;
                                }
                                let f = self.locate(cell);
                                (f.value, f.level, cell)
                            }
                        };
                        if value < 0 {
                            continue;
                        }
                        if level < low.0 {
                            low = (level, cell);
                        }
                        let on = (q % scale(level)) == IVec3::ZERO;
                        if on && (level > best.0 || (level == best.0 && value < best.1)) {
                            best = (level, value);
                        }
                    }
                    let new = match hanging {
                        None if best.1 != slot as i32 => {
                            let other = self.brick(best.1);
                            let l = (q - other.first()) / scale(other.level);
                            let j = index(l.x as usize, l.y as usize, l.z as usize);
                            (other.dist[j], other.relief.get(j))
                        }
                        Some(_) if low.0 < b.level => {
                            // Just inside the coarse brick, so that its own samples are read.
                            let cell = low.1.as_vec3();
                            match self.spot_at(q.as_vec3().clamp(cell + 1e-3, cell + 1.0 - 1e-3)) {
                                Ok(_) => {
                                    let other = self.brick(self.locate(low.1).value);
                                    let exact = |layer: &dyn Fn(usize) -> f32| {
                                        let local = (q - other.first()).as_vec3() / scale(other.level) as f32;
                                        mix_at(local, layer)
                                    };
                                    (
                                        exact(&|j| other.dist[j] as f32).round() as i16,
                                        exact(&|j| other.relief.get(j) as f32).round() as i16,
                                    )
                                }
                                Err(_) => continue,
                            }
                        }
                        _ => continue,
                    };
                    if new != (b.dist[i], b.relief.get(i)) {
                        result.push((i as u16, new.0, new.1));
                    }
                }
                result
            })
            .collect();
        self.each(slots, |n, b| {
            for &(i, d, _) in &changes[n] {
                b.dist[i as usize] = d;
            }
            if changes[n].iter().any(|c| c.2 != b.relief.get(c.0 as usize)) {
                let mut all: [i16; COUNT] = std::array::from_fn(|i| b.relief.get(i));
                for &(i, _, r) in &changes[n] {
                    all[i as usize] = r;
                }
                b.relief = Layer::from(all);
            }
        });
    }
}

fn index_of(c: IVec3) -> usize {
    index(c.x as usize, c.y as usize, c.z as usize)
}

/// Interpolate a brick layer at a place given in cells from its corner.
fn mix_at(local: Vec3, value: &dyn Fn(usize) -> f32) -> f32 {
    let low = local.floor().clamp(Vec3::ZERO, Vec3::splat(7.0));
    let f = local - low;
    let l = low.as_ivec3();
    (0..8)
        .map(|o| {
            let step = octant(o);
            let w: f32 = (0..3).map(|k| if step[k] == 1 { f[k] } else { 1.0 - f[k] }).product();
            let c = l + step;
            if w == 0.0 {
                0.0
            } else {
                w * value(index(c.x as usize, c.y as usize, c.z as usize))
            }
        })
        .sum()
}
