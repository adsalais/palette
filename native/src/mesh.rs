//! From voxels to triangles. Closed, also where bricks of different levels meet.

use crate::tree::*;
use glam::{DVec3, IVec3, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub struct Mesh {
    pub points: Vec<[f32; 3]>,
    pub faces: Vec<[u32; 3]>,
}

/// The cells around an edge that crosses the surface. A cell is a place in a brick, or a whole box.
struct Quad {
    cells: [u64; 4],
    cross: Vec3,
    out: bool,
}

const WHOLE: u64 = 1 << 63;

impl Tree {
    /// Every edge that crosses the surface gives a polygon of the three or four cells around it.
    fn quads(&self, slot: u32, relief: bool, visit: &mut dyn FnMut(Quad)) {
        let b = self.brick(slot as i32);
        let signs: [bool; COUNT] = std::array::from_fn(|i| b.field(i, relief) < 0.0);
        if signs.iter().all(|s| *s == signs[0]) {
            return;
        }
        let unit = scale(b.level);
        for axis in 0..3 {
            let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
            let step = [81, 9, 1][axis];
            for i in 0..COUNT {
                let c = corner(i);
                if c[axis] == 8 || signs[i] == signs[i + step] {
                    continue;
                }
                let q = b.first() + c * unit;
                let mut cells = [0; 4];
                let mut mine = true;
                for (k, (a, d)) in [(0, 0), (-1, 0), (-1, -1), (0, -1)].into_iter().enumerate() {
                    let mut near = q;
                    near[u] += a;
                    near[v] += d;
                    let near = near.clamp(IVec3::ZERO, IVec3::splat(FINE - 1));
                    let local = (near - b.first()).div_euclid(IVec3::splat(unit));
                    let own = local.cmpge(IVec3::ZERO).all() && local.cmplt(IVec3::splat(8)).all();
                    let (value, level) = if own {
                        (slot as i32, b.level)
                    } else {
                        let f = self.locate(near);
                        (f.value, f.level)
                    };
                    if value < 0 {
                        let at = near >> (LEVELS + 2 - level);
                        cells[k] =
                            WHOLE | (level as u64) << 48 | (at.x as u64) << 32 | (at.y as u64) << 16 | at.z as u64;
                        continue;
                    }
                    // A finer brick has the same edge in halves. Of equal bricks, the first one makes it.
                    if level > b.level || (level == b.level && value < slot as i32) {
                        mine = false;
                        break;
                    }
                    let l = if own {
                        local
                    } else {
                        let other = self.brick(value);
                        (near - other.first()) / scale(level)
                    };
                    cells[k] = (value as u64) << 9 | (l.x << 6 | l.y << 3 | l.z) as u64;
                }
                if !mine {
                    continue;
                }
                let (a, d) = (b.field(i, relief), b.field(i + step, relief));
                let mut cross = q.as_vec3();
                cross[axis] += a / (a - d) * unit as f32;
                visit(Quad { cells, cross, out: signs[i] });
            }
        }
    }

    pub fn mesh(&self, relief: bool) -> Mesh {
        let slots = self.slots();
        // First mark the cells that get a point, then number them.
        let marks: Vec<AtomicU64> = (0..self.bricks.len() * 8).map(|_| AtomicU64::new(0)).collect();
        let (count, mut whole) = slots
            .par_iter()
            .map(|&slot| {
                let (mut n, mut whole) = (0usize, vec![]);
                self.quads(slot, relief, &mut |quad| {
                    n += 1;
                    for c in quad.cells {
                        if c & WHOLE != 0 {
                            whole.push(c);
                        } else {
                            marks[(c >> 6) as usize].fetch_or(1 << (c & 63), Relaxed);
                        }
                    }
                });
                (n, whole)
            })
            .reduce(
                || (0, vec![]),
                |mut a, b| {
                    a.1.extend(b.1);
                    (a.0 + b.0, a.1)
                },
            );
        let marks: Vec<u64> = marks.into_iter().map(AtomicU64::into_inner).collect();
        let mut base = Vec::with_capacity(marks.len());
        let mut total = 0u32;
        for m in &marks {
            base.push(total);
            total += m.count_ones();
        }
        whole.sort_unstable();
        whole.dedup();
        let whole: HashMap<u64, u32> = whole.into_iter().zip(total..).collect();
        let number = |c: u64| {
            if c & WHOLE != 0 {
                return whole[&c];
            }
            let i = (c >> 6) as usize;
            base[i] + (marks[i] & ((1 << (c & 63)) - 1)).count_ones()
        };
        let mut sums = vec![([0f32; 3], 0u32); total as usize + whole.len()];
        let mut faces = Vec::with_capacity(2 * count);
        for part in slots.chunks(4096) {
            let some: Vec<Vec<([u32; 4], Vec3)>> = part
                .par_iter()
                .map(|&slot| {
                    let mut result = vec![];
                    self.quads(slot, relief, &mut |quad| {
                        let mut ids = quad.cells.map(number);
                        if !quad.out {
                            ids.reverse();
                        }
                        result.push((ids, quad.cross));
                    });
                    result
                })
                .collect();
            for (ids, cross) in some.into_iter().flatten() {
                for k in 0..4 {
                    // A cell can appear twice around one edge. Count the edge once for it.
                    if !ids[..k].contains(&ids[k]) {
                        let sum = &mut sums[ids[k] as usize];
                        for (s, c) in sum.0.iter_mut().zip(cross.to_array()) {
                            *s += c;
                        }
                        sum.1 += 1;
                    }
                }
                for [a, b, c] in [[ids[0], ids[1], ids[2]], [ids[0], ids[2], ids[3]]] {
                    if a != b && b != c && a != c {
                        faces.push([a, b, c]);
                    }
                }
            }
        }
        let points =
            sums.into_par_iter().map(|(s, n)| place(Vec3::from_array(s) / n.max(1) as f32).to_array()).collect();
        Mesh { points, faces }
    }
}

impl Mesh {
    /// Drop pieces with fewer than `least` triangles: crumbs that brushes can leave.
    pub fn without_crumbs(self, least: usize) -> Mesh {
        let mut parent: Vec<u32> = (0..self.points.len() as u32).collect();
        fn root(parent: &mut [u32], mut i: u32) -> u32 {
            while parent[i as usize] != i {
                parent[i as usize] = parent[parent[i as usize] as usize];
                i = parent[i as usize];
            }
            i
        }
        for f in &self.faces {
            let a = root(&mut parent, f[0]);
            for &v in &f[1..] {
                let b = root(&mut parent, v);
                parent[b as usize] = a;
            }
        }
        let mut size = vec![0usize; self.points.len()];
        for f in &self.faces {
            size[root(&mut parent, f[0]) as usize] += 1;
        }
        let mut number = vec![u32::MAX; self.points.len()];
        let mut points = vec![];
        let mut faces = self.faces;
        faces.retain(|f| size[root(&mut parent, f[0]) as usize] >= least);
        for f in &mut faces {
            for v in f {
                let old = *v as usize;
                if number[old] == u32::MAX {
                    number[old] = points.len() as u32;
                    points.push(self.points[old]);
                }
                *v = number[old];
            }
        }
        Mesh { points, faces }
    }

    /// Unit normals, weighted by area.
    pub fn normals(&self) -> Vec<[f32; 3]> {
        let mut sums = vec![Vec3::ZERO; self.points.len()];
        for f in &self.faces {
            let [a, b, c] = f.map(|v| Vec3::from_array(self.points[v as usize]).as_dvec3());
            let n: DVec3 = (b - a).cross(c - a) * 1e6;
            for v in f {
                sums[*v as usize] += n.as_vec3();
            }
        }
        sums.into_iter().map(|n| n.normalize_or_zero().to_array()).collect()
    }
}
