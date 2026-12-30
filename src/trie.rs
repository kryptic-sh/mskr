//! Compact, `Send + Sync` byte-prefix trie over a tokenizer vocabulary.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::iter::FusedIterator;

use crate::Error;
use crate::Result;
use crate::TokenId;

/// Identifier of a node inside a [`TokenTrie`].
pub type TrieNodeId = u32;

/// An outgoing byte transition from a parent trie node to a child [`TrieNodeId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrieEdge {
    /// Transition byte value.
    pub byte: u8,
    /// Target child node identifier.
    pub child: TrieNodeId,
}

/// Classification of an entry in a [`TokenTrie`] vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenEntry<'a> {
    /// Ordinary byte-emitting token (possibly empty or non-UTF-8).
    Normal(&'a [u8]),
    /// Atomic special or control token that never matches ordinary byte literals.
    Special(&'a str),
    /// Unused or padded logit slot that matches neither bytes nor named special tokens.
    Unused,
}

/// Node visit metadata yielded by [`TokenTrie`] traversals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrieStep<'a> {
    /// Identifier of the visited trie node.
    pub node: TrieNodeId,
    /// Parent node identifier along the traversal, or `None` for the traversal root
    /// ([`TokenTrie::ROOT`] for [`TokenTrie::dfs`] and [`TokenTrie::bfs`], or `start` for
    /// [`TokenTrie::dfs_from`], [`TokenTrie::bfs_from`], and [`TokenTrie::walk_dfs`]).
    pub parent: Option<TrieNodeId>,
    /// Incoming edge byte from `parent`, or `None` for the traversal root.
    pub byte: Option<u8>,
    /// Byte depth relative to the traversal root (`0` at the traversal root).
    pub depth: usize,
    /// Normal token IDs whose byte sequence ends at `node`, in ascending order.
    pub tokens: &'a [TokenId],
}

/// Flow-control signal returned by a visitor passed to [`TokenTrie::walk_dfs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraversalAction {
    /// Continue descending into this node's children.
    Continue,
    /// Skip this node's descendants and move to the next sibling.
    SkipChildren,
    /// Halt the entire traversal immediately.
    Stop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenSlotKind {
    Normal,
    Special,
    Unused,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TokenSlot {
    kind: TokenSlotKind,
    start: u32,
    len: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrieNode {
    byte: u8,
    edge_start: u32,
    edge_len: u16,
    token_start: u32,
    token_len: u32,
}

/// Compact, immutable, `Send + Sync` byte-prefix trie over a tokenizer vocabulary.
///
/// Ordinary tokens are indexed by their raw decoded bytes (including empty byte sequences and
/// duplicate byte sequences mapped to multiple [`TokenId`]s). Special tokens are stored
/// separately in name/ID lookup tables so they never match ordinary byte literals, and any
/// padding slots beyond the base vocabulary are tracked as [`TokenEntry::Unused`].
#[derive(Debug, Clone)]
pub struct TokenTrie {
    nodes: Vec<TrieNode>,
    edges: Vec<TrieEdge>,
    terminal_tokens: Vec<TokenId>,
    slots: Vec<TokenSlot>,
    byte_pool: Vec<u8>,
    special_ids: Vec<TokenId>,
    special_name_to_id: HashMap<String, TokenId>,
    eos_ids: Vec<TokenId>,
    bos_id: Option<TokenId>,
    pad_id: Option<TokenId>,
    unk_id: Option<TokenId>,
    eot_id: Option<TokenId>,
    max_token_len: usize,
}

impl TokenTrie {
    /// Node identifier of the trie root, representing the empty byte prefix `b""`.
    pub const ROOT: TrieNodeId = 0;

    /// Returns a [`TokenTrieBuilder`] for incremental vocabulary construction.
    #[must_use]
    pub fn builder() -> TokenTrieBuilder {
        TokenTrieBuilder::new()
    }

    /// Builds a [`TokenTrie`] directly from an iterator of ordinary byte tokens and `eos_ids`.
    ///
    /// Every element of `tokens` is added as an ordinary byte token in ascending [`TokenId`]
    /// order starting at `0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidVocab`] if `tokens` is empty, exceeds `u32::MAX` entries, or if
    /// any ID in `eos_ids` is out of range for the resulting vocabulary size.
    pub fn from_tokens<I, B>(tokens: I, eos_ids: &[TokenId]) -> Result<Self>
    where
        I: IntoIterator<Item = B>,
        B: AsRef<[u8]>,
    {
        let mut builder = TokenTrieBuilder::new();
        for token in tokens {
            builder.add_normal_token(token)?;
        }
        builder.eos_ids(eos_ids);
        builder.build()
    }

    /// Returns the total vocabulary width (including any unused padding slots).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.slots.len()
    }

    /// Returns the number of nodes in the byte trie.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the byte length of the longest ordinary token in the vocabulary.
    #[must_use]
    pub const fn max_token_len(&self) -> usize {
        self.max_token_len
    }

    /// Returns the deduplicated end-of-sequence token IDs in configured order.
    #[must_use]
    pub fn eos_ids(&self) -> &[TokenId] {
        &self.eos_ids
    }

    /// Returns `true` if `id` is listed in [`Self::eos_ids`].
    #[must_use]
    pub fn is_eos(&self, id: TokenId) -> bool {
        self.eos_ids.contains(&id)
    }

    /// Returns the configured beginning-of-sequence (`BOS`) token ID, if any.
    #[must_use]
    pub const fn bos_id(&self) -> Option<TokenId> {
        self.bos_id
    }

    /// Returns the configured padding (`PAD`) token ID, if any.
    #[must_use]
    pub const fn pad_id(&self) -> Option<TokenId> {
        self.pad_id
    }

    /// Returns the configured unknown (`UNK`) token ID, if any.
    #[must_use]
    pub const fn unk_id(&self) -> Option<TokenId> {
        self.unk_id
    }

    /// Returns the configured end-of-turn (`EOT`) token ID, if any.
    #[must_use]
    pub const fn eot_id(&self) -> Option<TokenId> {
        self.eot_id
    }

    /// Looks up the [`TokenId`] of a special token by its exact literal `name`.
    ///
    /// When multiple special tokens share the same non-empty name, the lowest [`TokenId`] is
    /// returned deterministically. Empty special-token names return `None`.
    #[must_use]
    pub fn special_token_id(&self, name: &str) -> Option<TokenId> {
        self.special_name_to_id.get(name).copied()
    }

    /// Returns the literal name of `id` if `id` is a special token, otherwise `None`.
    #[must_use]
    pub fn special_token_name(&self, id: TokenId) -> Option<&str> {
        let slot = self.slots.get(id as usize)?;
        if slot.kind != TokenSlotKind::Special {
            return None;
        }
        let slice = self.slot_slice(slot);
        std::str::from_utf8(slice).ok()
    }

    /// Returns all special token IDs in ascending order.
    #[must_use]
    pub fn special_token_ids(&self) -> &[TokenId] {
        &self.special_ids
    }

    /// Iterates over all `(TokenId, name)` pairs for special tokens in ascending [`TokenId`] order.
    pub fn special_tokens(&self) -> impl ExactSizeIterator<Item = (TokenId, &str)> + '_ {
        self.special_ids.iter().map(|&id| {
            let name = self.special_token_name(id).unwrap_or("");
            (id, name)
        })
    }

    /// Returns the raw byte slice for `id` if it is an ordinary byte token, otherwise `None`.
    ///
    /// Special tokens, unused padding slots, and out-of-range IDs return `None`.
    #[must_use]
    pub fn token_bytes(&self, id: TokenId) -> Option<&[u8]> {
        let slot = self.slots.get(id as usize)?;
        if slot.kind != TokenSlotKind::Normal {
            return None;
        }
        Some(self.slot_slice(slot))
    }

    /// Returns the vocabulary classification and payload for `id`, or `None` if out of range.
    #[must_use]
    pub fn token_entry(&self, id: TokenId) -> Option<TokenEntry<'_>> {
        let slot = self.slots.get(id as usize)?;
        match slot.kind {
            TokenSlotKind::Normal => Some(TokenEntry::Normal(self.slot_slice(slot))),
            TokenSlotKind::Special => {
                let name = std::str::from_utf8(self.slot_slice(slot)).unwrap_or("");
                Some(TokenEntry::Special(name))
            }
            TokenSlotKind::Unused => Some(TokenEntry::Unused),
        }
    }

    /// Returns `true` if `id` is an ordinary byte token.
    #[must_use]
    pub fn is_normal(&self, id: TokenId) -> bool {
        self.slots
            .get(id as usize)
            .is_some_and(|slot| slot.kind == TokenSlotKind::Normal)
    }

    /// Returns `true` if `id` is a special token.
    #[must_use]
    pub fn is_special(&self, id: TokenId) -> bool {
        self.slots
            .get(id as usize)
            .is_some_and(|slot| slot.kind == TokenSlotKind::Special)
    }

    /// Returns `true` if `id` is an unused or padded vocabulary slot.
    #[must_use]
    pub fn is_unused(&self, id: TokenId) -> bool {
        self.slots
            .get(id as usize)
            .is_some_and(|slot| slot.kind == TokenSlotKind::Unused)
    }

    /// Returns `true` if `id` is an ordinary token with an empty byte sequence `b""`.
    #[must_use]
    pub fn is_empty_token(&self, id: TokenId) -> bool {
        self.token_bytes(id).is_some_and(<[u8]>::is_empty)
    }

    /// Returns all ordinary token IDs whose byte sequence is empty (`b""`), in ascending order.
    #[must_use]
    pub fn empty_tokens(&self) -> &[TokenId] {
        self.tokens_at(Self::ROOT)
    }

    /// Returns the outgoing edges from `node`, sorted ascending by transition byte.
    #[must_use]
    pub fn edges(&self, node: TrieNodeId) -> &[TrieEdge] {
        let Some(entry) = self.nodes.get(node as usize) else {
            return &[];
        };
        let start = entry.edge_start as usize;
        let end = start + usize::from(entry.edge_len);
        &self.edges[start..end]
    }

    /// Returns the ordinary token IDs terminating at `node`, in ascending order.
    #[must_use]
    pub fn tokens_at(&self, node: TrieNodeId) -> &[TokenId] {
        let Some(entry) = self.nodes.get(node as usize) else {
            return &[];
        };
        let start = entry.token_start as usize;
        let end = start + entry.token_len as usize;
        &self.terminal_tokens[start..end]
    }

    /// Returns the transition byte that enters `node`, or `None` for [`Self::ROOT`] or invalid IDs.
    #[must_use]
    pub fn node_byte(&self, node: TrieNodeId) -> Option<u8> {
        if node == Self::ROOT {
            return None;
        }
        self.nodes.get(node as usize).map(|entry| entry.byte)
    }

    /// Follows the single-byte edge `byte` out of `node`, returning the child node if present.
    #[must_use]
    pub fn child(&self, node: TrieNodeId, byte: u8) -> Option<TrieNodeId> {
        let edges = self.edges(node);
        edges
            .binary_search_by_key(&byte, |edge| edge.byte)
            .ok()
            .map(|idx| edges[idx].child)
    }

    /// Follows `prefix` starting from [`Self::ROOT`], returning the reached node if present.
    #[must_use]
    pub fn lookup_node(&self, prefix: &[u8]) -> Option<TrieNodeId> {
        let mut node = Self::ROOT;
        for &byte in prefix {
            node = self.child(node, byte)?;
        }
        Some(node)
    }

    /// Returns all ordinary token IDs whose byte sequence equals `bytes` exactly.
    #[must_use]
    pub fn lookup_exact(&self, bytes: &[u8]) -> &[TokenId] {
        match self.lookup_node(bytes) {
            Some(node) => self.tokens_at(node),
            None => &[],
        }
    }

    /// Returns an iterator yielding `(prefix_len, token_ids)` for every prefix of `input` that
    /// matches at least one ordinary token in the trie.
    ///
    /// If the vocabulary contains empty ordinary tokens (`b""`), the first item yielded has
    /// `prefix_len == 0`.
    pub fn prefix_matches<'a>(&'a self, input: &'a [u8]) -> PrefixMatches<'a> {
        PrefixMatches {
            trie: self,
            input,
            node: Self::ROOT,
            pos: 0,
            checked_root: false,
            done: false,
        }
    }

    /// Returns the longest non-empty prefix match `(prefix_len, token_ids)` for `input`, if any.
    #[must_use]
    pub fn longest_prefix_match(&self, input: &[u8]) -> Option<(usize, &[TokenId])> {
        let mut node = Self::ROOT;
        let mut best: Option<(usize, &[TokenId])> = None;
        for (idx, &byte) in input.iter().enumerate() {
            let Some(next) = self.child(node, byte) else {
                break;
            };
            node = next;
            let tokens = self.tokens_at(node);
            if !tokens.is_empty() {
                best = Some((idx + 1, tokens));
            }
        }
        best
    }

    /// Returns an iterative depth-first iterator over all nodes reachable from [`Self::ROOT`].
    pub fn dfs(&self) -> TrieDfs<'_> {
        self.dfs_from(Self::ROOT)
    }

    /// Returns an iterative depth-first iterator starting from `start`.
    pub fn dfs_from(&self, start: TrieNodeId) -> TrieDfs<'_> {
        let mut stack = Vec::new();
        if (start as usize) < self.nodes.len() {
            stack.push((start, None, None, 0));
        }
        TrieDfs { trie: self, stack }
    }

    /// Returns an iterative breadth-first iterator over all nodes reachable from [`Self::ROOT`].
    pub fn bfs(&self) -> TrieBfs<'_> {
        self.bfs_from(Self::ROOT)
    }

    /// Returns an iterative breadth-first iterator starting from `start`.
    pub fn bfs_from(&self, start: TrieNodeId) -> TrieBfs<'_> {
        let mut queue = VecDeque::new();
        if (start as usize) < self.nodes.len() {
            queue.push_back((start, None, None, 0));
        }
        TrieBfs { trie: self, queue }
    }

    /// Performs an iterative depth-first walk from `start`, passing each node's [`TrieStep`] and
    /// its accumulated byte prefix relative to `start`.
    ///
    /// Visitors can return [`TraversalAction::SkipChildren`] to prune dead subtrees or
    /// [`TraversalAction::Stop`] to terminate early.
    pub fn walk_dfs(
        &self,
        start: TrieNodeId,
        mut visitor: impl FnMut(TrieStep<'_>, &[u8]) -> TraversalAction,
    ) {
        if (start as usize) >= self.nodes.len() {
            return;
        }

        enum Frame {
            Enter {
                node: TrieNodeId,
                parent: Option<TrieNodeId>,
                byte: Option<u8>,
                depth: usize,
            },
            PopByte,
        }

        let mut prefix = Vec::new();
        let mut stack = vec![Frame::Enter {
            node: start,
            parent: None,
            byte: None,
            depth: 0,
        }];

        while let Some(frame) = stack.pop() {
            match frame {
                Frame::PopByte => {
                    prefix.pop();
                }
                Frame::Enter {
                    node,
                    parent,
                    byte,
                    depth,
                } => {
                    if let Some(b) = byte {
                        prefix.push(b);
                        stack.push(Frame::PopByte);
                    }
                    let step = TrieStep {
                        node,
                        parent,
                        byte,
                        depth,
                        tokens: self.tokens_at(node),
                    };
                    match visitor(step, &prefix) {
                        TraversalAction::Continue => {
                            let child_depth = depth + 1;
                            for edge in self.edges(node).iter().rev() {
                                stack.push(Frame::Enter {
                                    node: edge.child,
                                    parent: Some(node),
                                    byte: Some(edge.byte),
                                    depth: child_depth,
                                });
                            }
                        }
                        TraversalAction::SkipChildren => {}
                        TraversalAction::Stop => break,
                    }
                }
            }
        }
    }

    fn slot_slice(&self, slot: &TokenSlot) -> &[u8] {
        let start = slot.start as usize;
        let end = start + slot.len as usize;
        &self.byte_pool[start..end]
    }
}

/// Iterator over matching prefixes of an input byte slice in a [`TokenTrie`].
#[derive(Debug, Clone)]
pub struct PrefixMatches<'a> {
    trie: &'a TokenTrie,
    input: &'a [u8],
    node: TrieNodeId,
    pos: usize,
    checked_root: bool,
    done: bool,
}

impl<'a> Iterator for PrefixMatches<'a> {
    type Item = (usize, &'a [TokenId]);

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        if !self.checked_root {
            self.checked_root = true;
            let root_tokens = self.trie.tokens_at(TokenTrie::ROOT);
            if !root_tokens.is_empty() {
                return Some((0, root_tokens));
            }
        }
        while self.pos < self.input.len() {
            let byte = self.input[self.pos];
            let Some(next) = self.trie.child(self.node, byte) else {
                self.done = true;
                return None;
            };
            self.node = next;
            self.pos += 1;
            let tokens = self.trie.tokens_at(self.node);
            if !tokens.is_empty() {
                return Some((self.pos, tokens));
            }
        }
        self.done = true;
        None
    }
}

impl FusedIterator for PrefixMatches<'_> {}

/// Iterative depth-first iterator over nodes in a [`TokenTrie`].
#[derive(Debug, Clone)]
pub struct TrieDfs<'a> {
    trie: &'a TokenTrie,
    stack: Vec<(TrieNodeId, Option<TrieNodeId>, Option<u8>, usize)>,
}

impl<'a> Iterator for TrieDfs<'a> {
    type Item = TrieStep<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let (node, parent, byte, depth) = self.stack.pop()?;
        let child_depth = depth + 1;
        for edge in self.trie.edges(node).iter().rev() {
            self.stack
                .push((edge.child, Some(node), Some(edge.byte), child_depth));
        }
        Some(TrieStep {
            node,
            parent,
            byte,
            depth,
            tokens: self.trie.tokens_at(node),
        })
    }
}

impl FusedIterator for TrieDfs<'_> {}

/// Iterative breadth-first iterator over nodes in a [`TokenTrie`].
#[derive(Debug, Clone)]
pub struct TrieBfs<'a> {
    trie: &'a TokenTrie,
    queue: VecDeque<(TrieNodeId, Option<TrieNodeId>, Option<u8>, usize)>,
}

impl<'a> Iterator for TrieBfs<'a> {
    type Item = TrieStep<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let (node, parent, byte, depth) = self.queue.pop_front()?;
        let child_depth = depth + 1;
        for edge in self.trie.edges(node) {
            self.queue
                .push_back((edge.child, Some(node), Some(edge.byte), child_depth));
        }
        Some(TrieStep {
            node,
            parent,
            byte,
            depth,
            tokens: self.trie.tokens_at(node),
        })
    }
}

impl FusedIterator for TrieBfs<'_> {}

#[derive(Debug, Clone)]
enum BuildEntry {
    Normal(Vec<u8>),
    Special(String),
    Unused,
}

#[derive(Debug, Default)]
struct BuildNode {
    byte: u8,
    children: Vec<(u8, usize)>,
    tokens: Vec<TokenId>,
}

/// Incremental builder for [`TokenTrie`].
#[derive(Debug, Default)]
pub struct TokenTrieBuilder {
    entries: Vec<BuildEntry>,
    padded_vocab_size: Option<usize>,
    eos_ids: Vec<TokenId>,
    bos_id: Option<TokenId>,
    pad_id: Option<TokenId>,
    unk_id: Option<TokenId>,
    eot_id: Option<TokenId>,
}

impl TokenTrieBuilder {
    /// Creates an empty [`TokenTrieBuilder`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty [`TokenTrieBuilder`] with pre-allocated capacity for `capacity` tokens.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            ..Self::default()
        }
    }

    /// Appends an ordinary byte token and returns its assigned [`TokenId`].
    ///
    /// Duplicate byte sequences and empty byte slices (`b""`) are accepted; all IDs sharing a
    /// byte sequence are preserved on the corresponding trie node.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidVocab`] if the vocabulary would exceed `u32::MAX` tokens.
    pub fn add_normal_token(&mut self, bytes: impl AsRef<[u8]>) -> Result<TokenId> {
        let id = self.next_token_id()?;
        self.entries
            .push(BuildEntry::Normal(bytes.as_ref().to_vec()));
        Ok(id)
    }

    /// Appends a special or control token and returns its assigned [`TokenId`].
    ///
    /// Special tokens are excluded from the ordinary byte trie so they never match literal byte
    /// sequences in a grammar.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidVocab`] if the vocabulary would exceed `u32::MAX` tokens.
    pub fn add_special_token(&mut self, name: impl Into<String>) -> Result<TokenId> {
        let id = self.next_token_id()?;
        self.entries.push(BuildEntry::Special(name.into()));
        Ok(id)
    }

    /// Appends an unused vocabulary slot and returns its assigned [`TokenId`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidVocab`] if the vocabulary would exceed `u32::MAX` tokens.
    pub fn add_unused_token(&mut self) -> Result<TokenId> {
        let id = self.next_token_id()?;
        self.entries.push(BuildEntry::Unused);
        Ok(id)
    }

    /// Sets the target padded vocabulary size.
    ///
    /// Slots between the number of added tokens and `vocab_size` are filled as unused padding
    /// slots. Passing a `vocab_size` smaller than the number of added tokens causes
    /// [`Self::build`] to return [`Error::InvalidVocab`].
    pub fn pad_to_vocab_size(&mut self, vocab_size: usize) -> &mut Self {
        self.padded_vocab_size = Some(vocab_size);
        self
    }

    /// Configures the end-of-sequence (`EOS`) token IDs.
    ///
    /// Duplicates are removed during [`Self::build`] while preserving first-seen order.
    pub fn eos_ids(&mut self, eos_ids: &[TokenId]) -> &mut Self {
        self.eos_ids.clear();
        self.eos_ids.extend_from_slice(eos_ids);
        self
    }

    /// Configures the beginning-of-sequence (`BOS`) token ID.
    pub fn bos_id(&mut self, id: Option<TokenId>) -> &mut Self {
        self.bos_id = id;
        self
    }

    /// Configures the padding (`PAD`) token ID.
    pub fn pad_id(&mut self, id: Option<TokenId>) -> &mut Self {
        self.pad_id = id;
        self
    }

    /// Configures the unknown (`UNK`) token ID.
    pub fn unk_id(&mut self, id: Option<TokenId>) -> &mut Self {
        self.unk_id = id;
        self
    }

    /// Configures the end-of-turn (`EOT`) token ID.
    pub fn eot_id(&mut self, id: Option<TokenId>) -> &mut Self {
        self.eot_id = id;
        self
    }

    /// Validates all entries and boundary IDs, then compacts the trie into a [`TokenTrie`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidVocab`] if:
    /// - the vocabulary is empty,
    /// - the padded `vocab_size` is smaller than the number of added tokens or exceeds `u32::MAX`,
    /// - any ID in `eos_ids`, `bos_id`, `pad_id`, `unk_id`, or `eot_id` is `>= vocab_size`, or
    /// - internal trie tables exceed `u32::MAX` elements.
    pub fn build(mut self) -> Result<TokenTrie> {
        let base_len = self.entries.len();
        let vocab_size = match self.padded_vocab_size {
            Some(target) if target < base_len => {
                return Err(Error::invalid_vocab(format!(
                    "padded vocab_size ({target}) is smaller than token count ({base_len})"
                )));
            }
            Some(target) => target,
            None => base_len,
        };

        if vocab_size == 0 {
            return Err(Error::invalid_vocab("vocabulary must not be empty"));
        }
        if u32::try_from(vocab_size).is_err() {
            return Err(Error::invalid_vocab(format!(
                "vocab_size ({vocab_size}) exceeds u32::MAX"
            )));
        }

        let mut deduped_eos = Vec::with_capacity(self.eos_ids.len());
        for &id in &self.eos_ids {
            validate_token_range(id, vocab_size, "eos")?;
            if !deduped_eos.contains(&id) {
                deduped_eos.push(id);
            }
        }
        validate_optional_token(self.bos_id, vocab_size, "bos")?;
        validate_optional_token(self.pad_id, vocab_size, "pad")?;
        validate_optional_token(self.unk_id, vocab_size, "unk")?;
        validate_optional_token(self.eot_id, vocab_size, "eot")?;

        while self.entries.len() < vocab_size {
            self.entries.push(BuildEntry::Unused);
        }

        let mut slots = Vec::with_capacity(vocab_size);
        let mut byte_pool = Vec::new();
        let mut special_ids = Vec::new();
        let mut special_name_to_id = HashMap::new();
        let mut build_nodes = vec![BuildNode::default()];
        let mut max_token_len = 0usize;

        for (raw_idx, entry) in self.entries.into_iter().enumerate() {
            let id = TokenId::try_from(raw_idx)
                .map_err(|_| Error::invalid_vocab("token ID exceeds u32::MAX"))?;
            match entry {
                BuildEntry::Normal(bytes) => {
                    max_token_len = max_token_len.max(bytes.len());
                    let start = push_pool_bytes(&mut byte_pool, &bytes)?;
                    let len = u32::try_from(bytes.len())
                        .map_err(|_| Error::invalid_vocab("token byte length exceeds u32::MAX"))?;
                    slots.push(TokenSlot {
                        kind: TokenSlotKind::Normal,
                        start,
                        len,
                    });
                    insert_into_build_trie(&mut build_nodes, &bytes, id);
                }
                BuildEntry::Special(name) => {
                    let raw = name.as_bytes();
                    let start = push_pool_bytes(&mut byte_pool, raw)?;
                    let len = u32::try_from(raw.len()).map_err(|_| {
                        Error::invalid_vocab("special token byte length exceeds u32::MAX")
                    })?;
                    slots.push(TokenSlot {
                        kind: TokenSlotKind::Special,
                        start,
                        len,
                    });
                    special_ids.push(id);
                    if !name.is_empty() {
                        special_name_to_id.entry(name).or_insert(id);
                    }
                }
                BuildEntry::Unused => {
                    slots.push(TokenSlot {
                        kind: TokenSlotKind::Unused,
                        start: 0,
                        len: 0,
                    });
                }
            }
        }

        let (nodes, edges, terminal_tokens) = flatten_bfs(&build_nodes)?;

        Ok(TokenTrie {
            nodes,
            edges,
            terminal_tokens,
            slots,
            byte_pool,
            special_ids,
            special_name_to_id,
            eos_ids: deduped_eos,
            bos_id: self.bos_id,
            pad_id: self.pad_id,
            unk_id: self.unk_id,
            eot_id: self.eot_id,
            max_token_len,
        })
    }

    fn next_token_id(&self) -> Result<TokenId> {
        TokenId::try_from(self.entries.len())
            .map_err(|_| Error::invalid_vocab("vocabulary size exceeds u32::MAX"))
    }
}

fn validate_token_range(id: TokenId, vocab_size: usize, label: &str) -> Result<()> {
    if (id as usize) >= vocab_size {
        return Err(Error::invalid_vocab(format!(
            "{label} token ID {id} is out of range for vocab_size {vocab_size}"
        )));
    }
    Ok(())
}

fn validate_optional_token(id: Option<TokenId>, vocab_size: usize, label: &str) -> Result<()> {
    if let Some(id) = id {
        validate_token_range(id, vocab_size, label)?;
    }
    Ok(())
}

fn push_pool_bytes(pool: &mut Vec<u8>, bytes: &[u8]) -> Result<u32> {
    let start = u32::try_from(pool.len())
        .map_err(|_| Error::invalid_vocab("vocabulary byte pool exceeds u32::MAX"))?;
    if u32::try_from(pool.len() + bytes.len()).is_err() {
        return Err(Error::invalid_vocab(
            "vocabulary byte pool exceeds u32::MAX",
        ));
    }
    pool.extend_from_slice(bytes);
    Ok(start)
}

fn insert_into_build_trie(nodes: &mut Vec<BuildNode>, bytes: &[u8], id: TokenId) {
    let mut current = 0usize;
    for &byte in bytes {
        let next = match nodes[current]
            .children
            .binary_search_by_key(&byte, |&(b, _)| b)
        {
            Ok(pos) => nodes[current].children[pos].1,
            Err(insert_pos) => {
                let new_idx = nodes.len();
                nodes.push(BuildNode {
                    byte,
                    children: Vec::new(),
                    tokens: Vec::new(),
                });
                nodes[current].children.insert(insert_pos, (byte, new_idx));
                new_idx
            }
        };
        current = next;
    }
    nodes[current].tokens.push(id);
}

fn flatten_bfs(build_nodes: &[BuildNode]) -> Result<(Vec<TrieNode>, Vec<TrieEdge>, Vec<TokenId>)> {
    let node_count = build_nodes.len();
    if u32::try_from(node_count).is_err() {
        return Err(Error::invalid_vocab("trie node count exceeds u32::MAX"));
    }

    let mut remap = vec![0u32; node_count];
    let mut bfs_order = Vec::with_capacity(node_count);
    let mut queue = VecDeque::with_capacity(node_count);
    queue.push_back(0usize);

    while let Some(old_idx) = queue.pop_front() {
        let new_idx = u32::try_from(bfs_order.len())
            .map_err(|_| Error::invalid_vocab("trie node count exceeds u32::MAX"))?;
        remap[old_idx] = new_idx;
        bfs_order.push(old_idx);
        for &(_, child_old) in &build_nodes[old_idx].children {
            queue.push_back(child_old);
        }
    }

    let mut nodes = Vec::with_capacity(node_count);
    let mut edges = Vec::new();
    let mut terminal_tokens = Vec::new();

    for old_idx in bfs_order {
        let src = &build_nodes[old_idx];
        let edge_start = u32::try_from(edges.len())
            .map_err(|_| Error::invalid_vocab("trie edge count exceeds u32::MAX"))?;
        let edge_len = u16::try_from(src.children.len())
            .map_err(|_| Error::invalid_vocab("trie node edge count exceeds u16::MAX"))?;
        for &(byte, child_old) in &src.children {
            edges.push(TrieEdge {
                byte,
                child: remap[child_old],
            });
        }

        let token_start = u32::try_from(terminal_tokens.len())
            .map_err(|_| Error::invalid_vocab("trie terminal token count exceeds u32::MAX"))?;
        let token_len = u32::try_from(src.tokens.len())
            .map_err(|_| Error::invalid_vocab("trie node terminal count exceeds u32::MAX"))?;
        terminal_tokens.extend_from_slice(&src.tokens);

        nodes.push(TrieNode {
            byte: src.byte,
            edge_start,
            edge_len,
            token_start,
            token_len,
        });
    }

    Ok((nodes, edges, terminal_tokens))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn token_trie_is_send_and_sync() {
        assert_send_sync::<TokenTrie>();
    }

    #[test]
    fn builder_handles_duplicates_empty_special_and_unused_tokens() {
        let mut builder = TokenTrie::builder();
        let bos = builder.add_special_token("<s>").unwrap();
        let eos = builder.add_special_token("</s>").unwrap();
        let empty = builder.add_normal_token(b"").unwrap();
        let dup_a = builder.add_normal_token(b"hi").unwrap();
        let dup_b = builder.add_normal_token(b"hi").unwrap();
        let prefix = builder.add_normal_token(b"h").unwrap();
        let special_like_bytes = builder.add_special_token("hi").unwrap();
        let raw_bytes = builder.add_normal_token([0xFF, 0x00]).unwrap();
        let unused = builder.add_unused_token().unwrap();

        builder
            .pad_to_vocab_size(11)
            .eos_ids(&[eos, eos, bos])
            .bos_id(Some(bos))
            .pad_id(Some(unused));

        let trie = builder.build().unwrap();
        assert_eq!(trie.vocab_size(), 11);
        assert_eq!(trie.eos_ids(), &[eos, bos]);
        assert!(trie.is_eos(eos));
        assert!(trie.is_eos(bos));
        assert!(!trie.is_eos(dup_a));
        assert_eq!(trie.bos_id(), Some(bos));
        assert_eq!(trie.pad_id(), Some(unused));
        assert_eq!(trie.max_token_len(), 2);

        // Special tokens never enter the byte trie and keep separate name lookup.
        assert!(trie.is_special(bos));
        assert!(trie.is_special(special_like_bytes));
        assert_eq!(trie.special_token_id("<s>"), Some(bos));
        assert_eq!(trie.special_token_id("hi"), Some(special_like_bytes));
        assert_eq!(trie.special_token_name(special_like_bytes), Some("hi"));
        assert_eq!(trie.token_bytes(special_like_bytes), None);

        // Unused and padded slots match neither bytes nor special names.
        assert!(trie.is_unused(unused));
        assert!(trie.is_unused(9));
        assert!(trie.is_unused(10));
        assert_eq!(trie.token_bytes(unused), None);
        assert_eq!(trie.token_bytes(10), None);
        assert_eq!(trie.token_entry(10), Some(TokenEntry::Unused));

        // Empty token lives at root and reports empty bytes.
        assert!(trie.is_empty_token(empty));
        assert_eq!(trie.token_bytes(empty), Some(&b""[..]));
        assert_eq!(trie.empty_tokens(), &[empty]);
        assert_eq!(trie.lookup_exact(b""), &[empty]);

        // Duplicate byte sequences map to all matching normal token IDs, never special IDs.
        assert_eq!(trie.lookup_exact(b"h"), &[prefix]);
        assert_eq!(trie.lookup_exact(b"hi"), &[dup_a, dup_b]);
        assert_eq!(trie.lookup_exact(&[0xFF, 0x00]), &[raw_bytes]);

        let matches: Vec<(usize, Vec<TokenId>)> = trie
            .prefix_matches(b"hi!")
            .map(|(len, ids)| (len, ids.to_vec()))
            .collect();
        assert_eq!(
            matches,
            vec![(0, vec![empty]), (1, vec![prefix]), (2, vec![dup_a, dup_b]),]
        );
        assert_eq!(
            trie.longest_prefix_match(b"hi!"),
            Some((2, &[dup_a, dup_b][..]))
        );
    }

    #[test]
    fn duplicate_special_names_resolve_deterministically_to_lowest_id() {
        let mut builder = TokenTrie::builder();
        let first = builder.add_special_token("<dup>").unwrap();
        let second = builder.add_special_token("<dup>").unwrap();
        let empty_special = builder.add_special_token("").unwrap();
        let trie = builder.build().unwrap();

        assert_eq!(trie.special_token_id("<dup>"), Some(first));
        assert_eq!(trie.special_token_name(first), Some("<dup>"));
        assert_eq!(trie.special_token_name(second), Some("<dup>"));
        assert_eq!(trie.special_token_id(""), None);
        assert_eq!(trie.special_token_name(empty_special), Some(""));
        assert_eq!(
            trie.special_tokens().collect::<Vec<_>>(),
            vec![(first, "<dup>"), (second, "<dup>"), (empty_special, "")]
        );
    }

    #[test]
    fn invalid_eos_and_boundary_ids_are_refused() {
        let err = TokenTrie::from_tokens([b"a", b"b"], &[2]).unwrap_err();
        assert!(matches!(err, Error::InvalidVocab { .. }));
        assert!(err.to_string().contains("eos token ID 2"));

        let empty_err = TokenTrie::from_tokens(std::iter::empty::<&[u8]>(), &[]).unwrap_err();
        assert!(matches!(empty_err, Error::InvalidVocab { .. }));

        let mut builder = TokenTrie::builder();
        builder.add_normal_token(b"a").unwrap();
        builder.add_normal_token(b"b").unwrap();
        builder.pad_to_vocab_size(1);
        let pad_err = builder.build().unwrap_err();
        assert!(matches!(pad_err, Error::InvalidVocab { .. }));

        let mut bos_builder = TokenTrie::builder();
        bos_builder.add_normal_token(b"a").unwrap();
        bos_builder.bos_id(Some(1));
        assert!(matches!(
            bos_builder.build().unwrap_err(),
            Error::InvalidVocab { .. }
        ));
    }

    #[test]
    fn dfs_bfs_and_pruned_walk_visit_expected_order() {
        let trie = TokenTrie::from_tokens(
            [
                b"ab".as_slice(),
                b"a".as_slice(),
                b"c".as_slice(),
                b"ac".as_slice(),
            ],
            &[],
        )
        .unwrap();

        let dfs_bytes: Vec<(Option<u8>, usize, Vec<TokenId>)> = trie
            .dfs()
            .map(|step| (step.byte, step.depth, step.tokens.to_vec()))
            .collect();
        assert_eq!(
            dfs_bytes,
            vec![
                (None, 0, vec![]),
                (Some(b'a'), 1, vec![1]),
                (Some(b'b'), 2, vec![0]),
                (Some(b'c'), 2, vec![3]),
                (Some(b'c'), 1, vec![2]),
            ]
        );

        let bfs_bytes: Vec<(Option<u8>, usize, Vec<TokenId>)> = trie
            .bfs()
            .map(|step| (step.byte, step.depth, step.tokens.to_vec()))
            .collect();
        assert_eq!(
            bfs_bytes,
            vec![
                (None, 0, vec![]),
                (Some(b'a'), 1, vec![1]),
                (Some(b'c'), 1, vec![2]),
                (Some(b'b'), 2, vec![0]),
                (Some(b'c'), 2, vec![3]),
            ]
        );

        let mut visited_prefixes = Vec::new();
        trie.walk_dfs(TokenTrie::ROOT, |_step, prefix| {
            visited_prefixes.push(prefix.to_vec());
            if prefix == b"a" {
                TraversalAction::SkipChildren
            } else {
                TraversalAction::Continue
            }
        });
        assert_eq!(
            visited_prefixes,
            vec![b"".to_vec(), b"a".to_vec(), b"c".to_vec()]
        );

        let mut stopped_at = Vec::new();
        trie.walk_dfs(TokenTrie::ROOT, |step, _prefix| {
            stopped_at.push(step.byte);
            if step.byte == Some(b'b') {
                TraversalAction::Stop
            } else {
                TraversalAction::Continue
            }
        });
        assert_eq!(stopped_at, vec![None, Some(b'a'), Some(b'b')]);
    }
}
