//! Voxels on disk.

use crate::tree::*;
use glam::IVec3;
use std::io::{BufReader, BufWriter, Error, ErrorKind, Read, Result, Write};

const MAGIC: &[u8; 8] = b"palvox01";

fn put(out: &mut impl Write, values: &[i32]) -> Result<()> {
    values.iter().try_for_each(|v| out.write_all(&v.to_le_bytes()))
}

fn number(from: &mut impl Read) -> Result<i32> {
    let mut b = [0; 4];
    from.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

trait Plain: Copy + PartialEq {
    const SIZE: usize;
    fn put(self, out: &mut Vec<u8>);
    fn get(b: &[u8]) -> Self;
}

impl Plain for u8 {
    const SIZE: usize = 1;
    fn put(self, out: &mut Vec<u8>) {
        out.push(self);
    }
    fn get(b: &[u8]) -> Self {
        b[0]
    }
}

impl Plain for i16 {
    const SIZE: usize = 2;
    fn put(self, out: &mut Vec<u8>) {
        out.extend(self.to_le_bytes());
    }
    fn get(b: &[u8]) -> Self {
        i16::from_le_bytes([b[0], b[1]])
    }
}

impl Plain for [u8; 3] {
    const SIZE: usize = 3;
    fn put(self, out: &mut Vec<u8>) {
        out.extend(self);
    }
    fn get(b: &[u8]) -> Self {
        [b[0], b[1], b[2]]
    }
}

fn put_layer<T: Plain>(out: &mut Vec<u8>, layer: &Layer<T>) {
    match layer {
        Layer::One(v) => {
            out.push(0);
            v.put(out);
        }
        Layer::All(a) => {
            out.push(1);
            a.iter().for_each(|v| v.put(out));
        }
    }
}

fn layer<T: Plain>(from: &mut impl Read) -> Result<Layer<T>> {
    let mut full = [0];
    from.read_exact(&mut full)?;
    let mut b = vec![0; if full[0] == 1 { COUNT } else { 1 } * T::SIZE];
    from.read_exact(&mut b)?;
    Ok(if full[0] == 1 {
        Layer::All(Box::new(std::array::from_fn(|i| T::get(&b[i * T::SIZE..]))))
    } else {
        Layer::One(T::get(&b))
    })
}

impl Tree {
    pub fn save(&self, path: &str) -> Result<()> {
        // A stopped run must not leave half a file.
        let part = format!("{path}.part");
        let mut out = BufWriter::with_capacity(1 << 20, std::fs::File::create(&part)?);
        out.write_all(MAGIC)?;
        put(&mut out, &[self.nodes.len() as i32, self.bricks.iter().flatten().count() as i32])?;
        put(&mut out, &self.nodes)?;
        for (node, &slot) in self.nodes.iter().enumerate().filter(|(_, s)| **s >= 0) {
            let b = self.brick(slot);
            put(&mut out, &[node as i32, b.at.x, b.at.y, b.at.z, b.level])?;
            let mut bytes = Vec::with_capacity(8192);
            b.dist.iter().for_each(|d| d.put(&mut bytes));
            put_layer(&mut bytes, &b.relief);
            put_layer(&mut bytes, &b.rgb);
            put_layer(&mut bytes, &b.edit);
            put_layer(&mut bytes, &b.metal);
            put_layer(&mut bytes, &b.rough);
            out.write_all(&bytes)?;
        }
        out.flush()?;
        drop(out);
        std::fs::rename(part, path)
    }

    pub fn load(path: &str) -> Result<Self> {
        let mut from = BufReader::with_capacity(1 << 20, std::fs::File::open(path)?);
        let mut magic = [0; 8];
        from.read_exact(&mut magic)?;
        let bad = || Error::new(ErrorKind::InvalidData, format!("{path} does not hold voxels"));
        if &magic != MAGIC {
            return Err(bad());
        }
        let (nodes, bricks) = (number(&mut from)?, number(&mut from)?);
        if nodes < TOP * TOP * TOP || bricks < 0 || bricks > nodes {
            return Err(bad());
        }
        let mut tree =
            Tree { nodes: (0..nodes).map(|_| number(&mut from)).collect::<Result<_>>()?, ..Default::default() };
        for _ in 0..bricks {
            let node = number(&mut from)? as usize;
            let at = IVec3::new(number(&mut from)?, number(&mut from)?, number(&mut from)?);
            let level = number(&mut from)?;
            if node >= tree.nodes.len() || !(0..LEVELS).contains(&level) {
                return Err(bad());
            }
            let mut dist = [0; 2 * COUNT];
            from.read_exact(&mut dist)?;
            let brick = Brick {
                at,
                level,
                dist: std::array::from_fn(|i| i16::get(&dist[2 * i..])),
                relief: layer(&mut from)?,
                rgb: layer(&mut from)?,
                edit: layer(&mut from)?,
                metal: layer(&mut from)?,
                rough: layer(&mut from)?,
            };
            tree.insert(node, brick);
        }
        Ok(tree)
    }
}
