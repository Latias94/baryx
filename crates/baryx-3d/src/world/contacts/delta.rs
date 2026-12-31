//! Only the appended suffix needs an index. AVL nodes have the same offsets as
//! their pairs in that suffix. A threaded successor makes read-side merges linear.
use super::*;

const END: u32 = u32::MAX;
#[derive(Clone)]
struct Node {
    child: [u32; 2],
    next: u32,
    height: u8,
}
#[derive(Clone)]
pub(super) struct Delta {
    nodes: Vec<Node>,
    root: u32,
    first: u32,
    destination: Vec<u32>,
}
impl Default for Delta {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            root: END,
            first: END,
            destination: Vec::new(),
        }
    }
}
impl Delta {
    pub(super) fn clear(&mut self) {
        self.nodes.clear();
        self.root = END;
        self.first = END;
    }
    pub(super) fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
    pub(super) fn reserve(&mut self, n: usize) -> Res {
        reserve(&mut self.nodes, n)?;
        reserve(&mut self.destination, n)
    }
    pub(super) fn append(&mut self, pairs: &[Pair]) {
        let i = pairs.len() - 1;
        if self.is_empty() && (i == 0 || pairs[i - 1].key <= pairs[i].key) {
            return;
        }
        let suffix = &pairs[i - self.nodes.len()..];
        let new = self.nodes.len() as u32;
        self.nodes.push(Node {
            child: [END; 2],
            next: END,
            height: 1,
        });
        self.root = self.insert(suffix, self.root, new, END);
    }
    fn height(&self, id: u32) -> u8 {
        self.nodes.get(id as usize).map_or(0, |n| n.height)
    }
    fn update(&mut self, i: usize) {
        let [l, r] = self.nodes[i].child;
        self.nodes[i].height = 1 + self.height(l).max(self.height(r));
    }
    fn promote(&mut self, root: u32, side: usize) -> u32 {
        let i = root as usize;
        let pivot = self.nodes[i].child[side] as usize;
        self.nodes[i].child[side] = self.nodes[pivot].child[1 - side];
        self.nodes[pivot].child[1 - side] = root;
        self.update(i);
        self.update(pivot);
        pivot as u32
    }
    // The AVL height bound also bounds recursion for the full u32 slot space.
    fn insert(&mut self, pairs: &[Pair], root: u32, new: u32, prev: u32) -> u32 {
        if root == END {
            let next = if prev == END {
                &mut self.first
            } else {
                &mut self.nodes[prev as usize].next
            };
            let old = ::core::mem::replace(next, new);
            self.nodes[new as usize].next = old;
            return new;
        }
        let i = root as usize;
        let side = usize::from(pairs[i].key <= pairs[new as usize].key);
        let prev = if side == 1 { root } else { prev };
        let child = self.insert(pairs, self.nodes[i].child[side], new, prev);
        self.nodes[i].child[side] = child;
        if self.height(child) > 1 + self.height(self.nodes[i].child[1 - side]) {
            let grandchildren = self.nodes[child as usize].child;
            if self.height(grandchildren[1 - side]) > self.height(grandchildren[side]) {
                self.nodes[i].child[side] = self.promote(child, 1 - side);
            }
            self.promote(root, side)
        } else {
            self.update(i);
            root
        }
    }
    fn merge<'a>(
        pairs: &'a [Pair],
        nodes: &'a [Node],
        mut next: u32,
    ) -> impl Iterator<Item = usize> + Clone + 'a {
        let end = pairs.len() - nodes.len();
        let mut prefix = 0;
        ::core::iter::from_fn(move || {
            if prefix < end && (next == END || pairs[prefix].key <= pairs[end + next as usize].key)
            {
                prefix += 1;
                Some(prefix - 1)
            } else if next != END {
                let i = next as usize;
                next = nodes[i].next;
                Some(end + i)
            } else {
                None
            }
        })
    }
    pub(super) fn ordered<'a>(
        &'a self,
        pairs: &'a [Pair],
    ) -> impl Iterator<Item = &'a Pair> + Clone {
        let (prefix, merged) = if self.is_empty() {
            (pairs, &pairs[..0])
        } else {
            (&pairs[..0], pairs)
        };
        prefix
            .iter()
            .chain(Self::merge(merged, &self.nodes, self.first).map(|i| &pairs[i]))
    }
    pub(super) fn materialize(&mut self, pairs: &mut [Pair]) -> bool {
        if self.is_empty() {
            return false;
        }
        self.destination.resize(pairs.len(), 0);
        for (dst, src) in Self::merge(pairs, &self.nodes, self.first).enumerate() {
            self.destination[src] = dst as u32;
        }
        for i in 0..pairs.len() {
            while self.destination[i] as usize != i {
                let j = self.destination[i] as usize;
                pairs.swap(i, j);
                self.destination.swap(i, j);
            }
        }
        self.clear();
        true
    }
}
