# MACE built-in charge/spin embedding: where it enters and how it trains

Source inspected: `mace-torch` **0.3.17** wheel from PyPI (latest on 2026-11-29). The same
module and wiring exist in 0.3.14; between the two versions `embeddings.py` differs only by a
two-line reshape fix for continuous features. Line numbers below are for 0.3.17.
Sections 1–4 come from reading the source; `check_builtin_embedding.py` then confirmed on 2026-11-29 that the module exists only when configured, that the state reaches the energy, and that the embedding trains from scratch (all five checks pass; see SETUP_LOG.md). That it enters only once, before the first interaction, rests on reading the code (section 2).

## 1. The module: `GenericJointEmbedding` (`mace/modules/embeddings.py`)

- L7–47: one embedder per feature named in `embedding_specs`.
  `categorical` → `nn.Embedding(num_classes, emb_dim)` (L31–32);
  `continuous` → `Linear → SiLU → Linear` (L33–38).
- L43–47: all feature embeddings are concatenated and passed through
  `Linear(total_dim → out_dim, bias=False)` followed by `SiLU`.
- L60–69 (forward): graph-level features (`per: "graph"`) are broadcast to atoms with
  `feat[batch]` (L63); categorical values get `+offset` and are cast to integer indices (L65).
- Output: one invariant vector per atom, `[N_nodes, out_dim]`.

## 2. Where it enters the model (`mace/modules/models.py`)

- L118–132 (`MACE.__init__`): built only if `embedding_specs` is not `None`, with
  `out_dim` = number of scalar (0e) channels in `hidden_irreps` (L116–117).
- **L522–529 (`ScaleShiftMACE.forward`)**, mirrored at L340–347 in `MACE.forward`:
  `node_feats += self.joint_embedding(data["batch"], features)`.
  This happens once, right after the species embedding (L506) and **before the first
  interaction block** (loop starts L548). Nothing re-injects charge or spin in later layers.
- L530–542: optional `embedding_readout` (`--use_embedding_readout`, default False,
  `arg_parser.py` L197–201) maps the conditioned node features straight to an additive
  per-atom energy, i.e. a learned state-dependent energy offset added to E0.

**Summary in one sentence:** the built-in feature is an additive, invariant, input-level
embedding of the scalar node features, applied once before message passing. That is the
baseline your per-layer FiLM conditioning (model C) has to beat; it does not do per-layer
scale-and-shift.

## 3. Does it train from scratch?

Yes, when you train a new model. The embedders are ordinary `nn.Embedding` / `nn.Linear`
modules created in `__init__` with PyTorch's default random initialisation, and they are
registered parameters of the model, so the optimiser trains them together with everything
else. There is no pretrained table.

Only when fine-tuning from a foundation model does special handling apply
(`mace/tools/finetuning_utils.py` L92–150): weights are copied for features whose spec
matches the foundation's exactly, and everything else is re-initialised uniformly in
[−0.05, 0.05]. We do not fine-tune, so this path is irrelevant to the ablation.

## 4. Data conventions (need these right before building the dataset)

- Keys: `total_charge` and `total_spin` (`tools/default_keys.py` L15–16); CLI flags
  `--total_charge_key`, `--total_spin_key` (`arg_parser.py` L731–742). Missing values default
  to charge 0.0 and spin 1.0 (`data/atomic_data.py` L377–399).
- **`total_spin` is the multiplicity 2S+1, not S.** Inferred from the default of 1.0 and from
  `extensions.py` L1169–1170, which uses `total_spin − 1` as the number of unpaired electrons.
  Not stated in a docstring, so I mark it as an inference. Our states are therefore
  (charge, multiplicity) = (0, 1), (+1, 2), (0, 3).
- Categorical index = value + `offset`. With no offset, a charge of −1 would index −1 (crash or
  silent wrap). For our states, `num_classes: 3, offset: 1` for charge and `num_classes: 4`
  for multiplicity is enough. The CLI help (L743–764) shows `num_classes: 201` for charge,
  which suggests an offset of 100 is the intended convention for wide ranges.
- The ASE calculator reads `atoms.info["charge"]` and `atoms.info["spin"]`
  (`calculators/mace.py` L193–198).

## 5. Things to decide for a fair ablation (flagging, not deciding)

1. **E0 is per element and state-blind.** The neutral-versus-cation energy gap (an
   ionisation energy, several eV) must be learned by the network unless
   `--use_embedding_readout True` is used. Whether the built-in model gets the embedding
   readout changes its parameter count and likely its accuracy on the cation. Pick one
   setting and state it.
2. **Per-node one-hot (model B) vs built-in (corrected 2026-11-30).** My first note said these might
   be near-duplicates. That was wrong for the obvious implementation. If the state one-hot is
   appended to `node_attrs` (the element one-hot), it reaches **every layer**: `node_attrs`
   feeds the self-connection `skip_tp` in each interaction block (`blocks.py` L1009, L1246)
   and the element-dependent weights of the symmetric contraction in each product block
   (`blocks.py` L510; on CPU the weights are linear in `node_attrs`). It also reaches E0
   (`atomic_energies_fn(node_attrs)`), which would give a per-state energy offset for free
   (see item 1). So the one-hot model is a crude per-layer conditioning, and a stronger
   baseline than the built-in embedding. Caveats: the GPU cuEquivariance path takes
   `node_attrs.argmax` (`blocks.py` L504) and would silently ignore the state (irrelevant on
   CPU, but worth one line in the report), and how the one-hot is wired must be specified
   exactly before it counts as model B.
3. `emb_dim` adds parameters; match total parameter counts across models or report them.

## 6. Independent check

`check_builtin_embedding.py` builds a tiny untrained `ScaleShiftMACE` with and without the
specs above and asserts: module present only with specs; energy changes with state; rotation
invariance per state; forces match finite differences; every embedding parameter receives a
gradient. Run on the WSL2 machine on 2026-11-29: all five checks pass.

## 7. Design decisions agreed with Fernando (2026-11-30)

Model labels follow the Bridging Plan (Project 1): **A** = unmodified MACE (no state),
**B** = state one-hot on every node, **C** = FiLM (Fernando's modification), plus
**Built-in** = MACE's own `embedding_specs` (added in the project scope). Earlier sections and
the 2026-11-29/30 discussion used B for built-in and A for one-hot; the labels below are the
correct ones.

1. **Same energy offset for every state-aware model.** Built-in runs with
   `--use_embedding_readout True`; B and C get an equivalent per-element, per-state offset.
   A (plain MACE) has none (state-blind baseline). Purpose: the constant part of the inter-state gap is handled
   equally, so differences reflect how the state enters the layers (controls a confounder).
   *Superseded later on 2026-11-30 (decisions log, row 3):* the shared offset became a fixed
   per-element E0 plus one constant per state and molecule, identical for Built-in, B and C,
   and Built-in runs **without** `--use_embedding_readout`. Model A gets per-element E0 fitted
   on all states pooled.
2. **Model B = state one-hot appended to `node_attrs`.** It is per-layer (additive, via
   learned weights), not a duplicate of Built-in. Ladder: A (none) → Built-in (once, input) →
   B (every layer, additive) → C (every layer, FiLM: h → γ(s)·h + β(s)). C may turn out no
   better than B; that is reported as is (the Bridging Plan says the same).
3. **Parameter counts reported for every model;** FiLM networks kept small (target: C within
   ~5% of B). If C is noticeably larger, add a width-matched B as a size control.
4. **Offset and the derived quantities.** The plan evaluates vertical ionization energy and
   singlet–triplet gap errors. These depend directly on the per-state offset of decision 1,
   so the offset must be identical across state-aware models and its fitting described.
