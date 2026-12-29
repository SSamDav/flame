# SamWiki journal block — 2026-12-20 (tasklets architecture search, tier 0 + tier 2)

Write as CHILDREN of the paper link block `- [[tasklets-...]]` (per the 2026-11-14 convention), not as loose blocks.

- Reprodução das baselines fecha dentro do ruído da Figura 2: gated_deltanet 0,7793 (.80), gated_deltaproduct 0,7337/.1393 (.74/.05), samba 0,6207 (.62), transformer 1,0000/0,9423/0,0057.
- O **precondicionador** (precond-GDN, sem atenção) já bate o GDN do paper em multi-recall: 0,9813 a 2 layers; a 4 layers cai para 0,8657 — profundidade prejudica.
- **Atenção NoPE resolve multi-recall** (~0,999) no grid de sweep, em todas as famílias (precond-GDN e GDP) e profundidades; RoPE não dá isso em modular-addition (0,0193 vs 0,4500).
- Nas **3 seeds** (LR fixo), NoPE 0,983 ± 0,017 vs controlo da mesma profundidade 0,941 ± 0,011 → +4,2 pts, ~3,6σ. Sugestivo, não `supported`.
- **modular-addition é loteria de seed** a 1M/12.500 steps: 0,025 ± 0,044 (NoPE), 0,029 ± 0,048 (controlo), 0,158 ± 0,273 (RoPE) — desvio > média em todos. O 0,45 do sweep não replicou em nenhuma seed.
- **Lições de método:** o melhor-do-sweep de 3 LRs inflaciona (controlo 0,8657 no sweep vs 0,93-0,95 nas seeds); avaliar sem `_reload_exact_weights` dá modelo não treinado nos modelos com Mamba (0,0000 vs 0,6207); um patch de `__init__` de biblioteca tem de passar kwargs por keyword (o NoPE perdia `layer_idx` e morria na 1ª validation).
- Evidência: grafo Flywheel `tasklets-architecture-search`, commit `4a51cdc` (E1 controlos, E2 grid tratamental, E3 seeds, H6 rejeitada). CSVs em `results/`.
