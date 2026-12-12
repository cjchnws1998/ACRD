# Model files

The trained weights are hosted on Hugging Face: https://huggingface.co/JinghuiMA/ACRD
No weights are stored in this GitHub repository.

| Model | File | Download | SHA256 |
|---|---|---|---|
| PARSeq | acrd_parseq_alpha075_seed0.pt | [link](https://huggingface.co/JinghuiMA/ACRD/resolve/main/acrd_parseq_alpha075_seed0.pt) | bfb5c34ccf1a47d2cd65c04b0fa3ae47a298508edadd1241fdea917d950b79a5 |
| ABINet | acrd_abinet_alpha075_seed0.pt | [link](https://huggingface.co/JinghuiMA/ACRD/resolve/main/acrd_abinet_alpha075_seed0.pt) | 3a5f3872cdce52e16a69ecaac21dfa609c90ca84b78649bbeefa3c07a561869a |

Load with `torch.load(path, map_location="cpu", weights_only=True)`.

The original recognizers come from https://github.com/baudm/parseq and https://github.com/FangShancheng/ABINet .

PARSeq-based weights: Apache-2.0.
ABINet-based weights retain the original ABINet license and are for academic and non-commercial use only. See ../LICENSE_ABINET for the full terms.
