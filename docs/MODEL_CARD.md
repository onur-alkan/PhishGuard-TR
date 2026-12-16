# Model cards — six Lock-B mappings

| Key | Family | Protocol | Notes |
|-----|--------|----------|-------|
| word_tfidf_logreg_normal | Word TF-IDF + LR | normal | Classical; local coef contributions |
| word_tfidf_logreg_heldout | Word TF-IDF + LR | heldout | Identity normalization winner |
| char_tfidf_linearsvc_normal | Char TF-IDF + LinearSVM | normal | Margin ≠ probability |
| char_tfidf_linearsvc_heldout | Char TF-IDF + LinearSVM | heldout | Margin ≠ probability |
| berturk_normal | BERTurk | normal | turkish_lower winner; no token attribution |
| berturk_heldout | BERTurk | heldout | One checkpoint loaded at a time |

Limitations: research estimates only; sklearn pickle version must match training (1.9.1); CPU Research Edition.
