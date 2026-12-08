# Use one AV-HuBERT/MuAViC codebase for E1–E3

Use the MuAViC-compatible AV-HuBERT source for all three runs. E1 and E2 keep the standard FFN decoder and differ only in modality (audio-only versus audio-visual); E3 uses the same audio-visual setup with H-MoE replacing the FFN. This separates the effect of adding vision (E1 vs E2) from the effect of H-MoE (E2 vs E3) without implementing separate model families.
