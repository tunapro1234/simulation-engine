"""Numbers-as-text predictor (no training): a frozen base language model (Qwen3-1.7B-Base) reads the person's purchase
counts in the 20 categories over the last PENCERE days as plain text and answers "will this customer buy in category X?";
the probability is P(yes) = sigmoid(logit(" Yes") - logit(" No")) at the answer position. It is the text control for soft_token.
Input: veri (kisiler, gecmis, kategoriler, kesim, donem_gun; hedef is never read), persona_yaz (unused).
Output: person × category grid, columns kisi, kategori, olasilik. Also holds the model loading, counts and yes/no readout
that soft_token and pasta import."""
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B-Base"  # pretrained only: no instruction tuning, no RLHF
HF = "/mnt/depo1/omega/sim/hf"   # weights live on the big disk, not the SSD
PENCERE = 365                    # days of history counted before the cutoff
PARTI = 64                       # sequences per GPU batch


def model_yukle(dikkat="sdpa"):
    """Loads the frozen model on the GPU; returns model, tokenizer and the token ids of " Yes" and " No"."""
    tok = AutoTokenizer.from_pretrained(MODEL, cache_dir=HF)
    model = AutoModelForCausalLM.from_pretrained(MODEL, cache_dir=HF, dtype=torch.bfloat16, attn_implementation=dikkat)
    evet, hayir = tok.encode(" Yes"), tok.encode(" No")
    assert len(evet) == len(hayir) == 1, "Yes/No must be single tokens"
    return model.cuda().eval().requires_grad_(False), tok, (evet[0], hayir[0])


def ad(kategori) -> str:
    """ABIS_BOOK -> book, CELLULAR_PHONE_CASE -> cellular phone case."""
    return kategori.removeprefix("ABIS_").replace("_", " ").lower()


def soru(kategori, kesim, gun) -> str:
    return (f"Question: Will this customer buy at least one item in the category \"{ad(kategori)}\" on Amazon "
            f"in the {gun} days starting {kesim:%B} {kesim.day}, {kesim.year}?\nAnswer (Yes or No):")


def sayilar(gecmis, kisiler, kategoriler, kesim) -> pd.DataFrame:
    """Purchases per person in each category in the PENCERE days before the cutoff, plus 'total' over all categories."""
    g = gecmis[(gecmis["tarih"] < kesim) & (gecmis["tarih"] >= kesim - pd.Timedelta(days=PENCERE))]
    s = g.groupby(["kisi", "kategori"]).size().unstack(fill_value=0).reindex(index=kisiler, columns=kategoriler, fill_value=0)
    s["total"] = g.groupby("kisi").size().reindex(kisiler, fill_value=0)
    return s


def evet_olasiligi(model, yesno, idler, isaret=None) -> np.ndarray:
    """P(yes) for each token-id list. Batches are left-padded (RoPE only sees relative positions, so padding is harmless).
    isaret (optional, a 0/1 list per token, e.g. "is persona") is padded the same way and passed on to the model as a
    keyword argument, where pasta's attention function picks it up."""
    sonuc, ek = [], {}
    for i in range(0, len(idler), PARTI):
        parca = idler[i:i + PARTI]
        L = max(map(len, parca))
        ids = torch.tensor([[0] * (L - len(x)) + x for x in parca], device="cuda")
        maske = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in parca], device="cuda")
        if isaret is not None:
            ek["isaret"] = torch.tensor([[0] * (L - len(x)) + x for x in isaret[i:i + PARTI]], device="cuda")
        with torch.no_grad():
            lg = model(input_ids=ids, attention_mask=maske, logits_to_keep=1, **ek).logits[:, -1].float()
        sonuc.append(torch.sigmoid(lg[:, yesno[0]] - lg[:, yesno[1]]).cpu().numpy())
    return np.concatenate(sonuc)


def tahmin(veri, persona_yaz=None) -> pd.DataFrame:
    kisiler, kategoriler = list(veri["kisiler"]["kisi"]), list(veri["kategoriler"])
    model, tok, yesno = model_yukle()
    s = sayilar(veri["gecmis"], kisiler, kategoriler, veri["kesim"])
    sorular = [tok.encode("\n\n" + soru(k, veri["kesim"], veri["donem_gun"])) for k in kategoriler]
    idler = []
    for kisi, r in s.iterrows():
        metin = (f"An Amazon customer's purchases in the last {PENCERE} days: {r['total']} in total; "
                 + ", ".join(f"{ad(k)}: {r[k]}" for k in kategoriler) + ".")
        on = tok.encode(metin)
        idler += [on + q for q in sorular]
    olasilik = evet_olasiligi(model, yesno, idler)
    del model
    torch.cuda.empty_cache()
    izgara = pd.MultiIndex.from_product([kisiler, kategoriler], names=["kisi", "kategori"])
    return izgara.to_frame(index=False).assign(olasilik=olasilik)
