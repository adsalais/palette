//! The first voxels, from the points of the generated octree.

use crate::tree::*;
use glam::{IVec3, Vec3};
use rayon::prelude::*;
use std::collections::HashMap;

/// Surface points in a grid, to find the ones near a place.
pub struct Cloud<'a> {
    points: &'a [Vec3],
    normals: &'a [Vec3],
    /// Point numbers, ordered by cell, and where each cell starts.
    order: Vec<u32>,
    cells: HashMap<IVec3, (u32, u32)>,
    size: f32,
}

impl<'a> Cloud<'a> {
    pub fn new(points: &'a [Vec3], normals: &'a [Vec3], size: f32) -> Self {
        let cell = |i: u32| ((points[i as usize] + BOUND) / size).floor().as_ivec3();
        let mut order: Vec<u32> = (0..points.len() as u32).collect();
        order.par_sort_unstable_by_key(|&i| (cell(i).to_array(), i));
        let mut cells = HashMap::new();
        let mut first = 0;
        for i in 1..=order.len() {
            if i == order.len() || cell(order[i]) != cell(order[first]) {
                cells.insert(cell(order[first]), (first as u32, i as u32));
                first = i;
            }
        }
        Cloud { points, normals, order, cells, size }
    }

    fn near(&self, p: Vec3, mut visit: impl FnMut(usize)) {
        let at = ((p + BOUND) / self.size).floor().as_ivec3();
        for x in -1..=1 {
            for y in -1..=1 {
                for z in -1..=1 {
                    if let Some(&(a, b)) = self.cells.get(&(at + IVec3::new(x, y, z))) {
                        self.order[a as usize..b as usize].iter().for_each(|&i| visit(i as usize));
                    }
                }
            }
        }
    }

    /// Distance to the nearest point, and the height above the planes of the points around it.
    fn height(&self, p: Vec3, width: f32) -> Option<(f32, f32)> {
        let mut best = (f32::MAX, 0);
        self.near(p, |i| {
            let d = p.distance_squared(self.points[i]);
            if d < best.0 {
                best = (d, i);
            }
        });
        if best.0 == f32::MAX {
            return None;
        }
        let own = self.normals[best.1];
        let (mut sum, mut total) = (0.0, 0.0);
        self.near(p, |i| {
            let q = p - self.points[i];
            // Not the other side of a thin part.
            if self.normals[i].dot(own) > 0.3 {
                let w = (-(q.length_squared() - best.0) / (width * width)).exp();
                sum += w * q.dot(self.normals[i]);
                total += w;
            }
        });
        Some((best.0.sqrt(), sum / total))
    }
}

/// Which points belong to pieces of at least `share` of the largest one. Cells that touch are one piece.
pub fn pieces(cells: &[IVec3], share: f32) -> Vec<bool> {
    let number: HashMap<IVec3, u32> = cells.iter().copied().zip(0..).collect();
    let mut piece = vec![u32::MAX; cells.len()];
    let mut sizes = vec![];
    for i in 0..cells.len() {
        if piece[i] != u32::MAX {
            continue;
        }
        let id = sizes.len() as u32;
        let mut stack = vec![i as u32];
        piece[i] = id;
        let mut size = 0usize;
        while let Some(j) = stack.pop() {
            size += 1;
            for k in 0..27 {
                let near = cells[j as usize] + IVec3::new(k / 9 - 1, k / 3 % 3 - 1, k % 3 - 1);
                if let Some(&n) = number.get(&near) {
                    if piece[n as usize] == u32::MAX {
                        piece[n as usize] = id;
                        stack.push(n);
                    }
                }
            }
        }
        sizes.push(size);
    }
    let least = sizes.iter().copied().max().unwrap_or(0) as f32 * share;
    piece.iter().map(|&p| sizes[p as usize] as f32 >= least).collect()
}

/// `boxes` get bricks, and `inside` tells for each of their samples whether it is in the solid. `centers` is
/// the same for the middle of every box. `cell` is the spacing of the points.
pub fn fill(points: &[Vec3], normals: &[Vec3], boxes: &[u32], inside: &[bool], centers: &[bool], cell: f32) -> Tree {
    let mut tree = Tree::default();
    for (node, &is) in tree.nodes.iter_mut().zip(centers) {
        *node = if is { INSIDE } else { OUTSIDE };
    }
    let cloud = Cloud::new(points, normals, 3.0 * cell);
    let bricks: Vec<Brick> = boxes
        .par_iter()
        .zip(inside.par_chunks(COUNT))
        .map(|(&node, inside)| {
            let i = node as i32;
            let mut brick = Brick::new(IVec3::new(i / (TOP * TOP), i / TOP % TOP, i % TOP), 0, 0.0);
            for i in 0..COUNT {
                let sign = if inside[i] { -1.0 } else { 1.0 };
                brick.dist[i] = pack(match cloud.height(brick.point(i), 1.1 * cell) {
                    Some((far, height)) if far < 1.6 * cell => height,
                    Some((far, _)) => sign * far,
                    None => sign * FAR,
                });
            }
            brick
        })
        .collect();
    for (&node, brick) in boxes.iter().zip(bricks) {
        tree.insert(node as usize, brick);
    }
    // Beyond the points near a sample, distances grow by one cell per cell.
    let slots = tree.slots();
    tree.each(&slots, |_, b| spread(&mut b.dist, pack(cell_size(0))));
    tree.join(&slots);
    tree
}

/// Replace distances that were only known to be large.
fn spread(dist: &mut [i16; COUNT], cell: i16) {
    let limit = pack(FAR);
    for _ in 0..8 {
        let old = *dist;
        for i in 0..COUNT {
            if old[i].abs() < limit {
                continue;
            }
            let c = corner(i);
            let mut best = limit;
            for (k, step) in [81, 9, 1].into_iter().enumerate() {
                if c[k] > 0 && (old[i - step] < 0) == (old[i] < 0) {
                    best = best.min(old[i - step].saturating_abs().saturating_add(cell));
                }
                if c[k] < 8 && (old[i + step] < 0) == (old[i] < 0) {
                    best = best.min(old[i + step].saturating_abs().saturating_add(cell));
                }
            }
            dist[i] = best * old[i].signum();
        }
    }
}
