"""PASTA-like attention steering (no training): the persona text (persona_yaz) goes in the prompt of a frozen base model
(Qwen3-1.7B-Base), and in layers KATMANLAR every attention score towards a persona token gets +log(ALFA), so the model
"looks at" the persona more. ALFA = 1 is exactly the plain prompt. Readout as in sayilar_metin: P(yes) = sigmoid(logit(" Yes") - logit(" No")).
Input: veri (kisiler, gecmis, kategoriler, kesim, donem_gun; hedef is never read), persona_yaz(kisi row, that person's history).
Output: person × category grid, columns kisi, kategori, olasilik. ALFA and KATMANLAR were chosen on acik persons only."""
import math
import pandas as pd
import torch
from transformers import AttentionInterface, AttentionMaskInterface
from transformers.masking_utils import eager_mask
from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
from model.tahminci.sayilar_metin.tahmin import evet_olasiligi, model_yukle, soru

ALFA = 2.0               # attention boost towards persona tokens
KATMANLAR = range(8, 20)  # which of the 28 layers are steered


def dikkat(module, query, key, value, attention_mask, isaret=None, **kw):
    """Eager attention; in steered layers adds log(ALFA) to the scores of keys marked by isaret (B, K)."""
    if isaret is not None and module.layer_idx in KATMANLAR:
        attention_mask = attention_mask + math.log(ALFA) * isaret[:, None, None, -key.shape[2]:].to(attention_mask.dtype)
    return eager_attention_forward(module, query, key, value, attention_mask, **kw)


AttentionInterface.register("pasta", dikkat)
AttentionMaskInterface.register("pasta", eager_mask)


def tahmin(veri, persona_yaz) -> pd.DataFrame:
    kisiler, gecmis, kategoriler = veri["kisiler"], veri["gecmis"], list(veri["kategoriler"])
    model, tok, yesno = model_yukle(dikkat="pasta")
    bas = tok.encode("About this customer:\n")
    sorular = [tok.encode("\n\n" + soru(k, veri["kesim"], veri["donem_gun"])) for k in kategoriler]
    gruplar = dict(tuple(gecmis.groupby("kisi")))
    idler, isaret = [], []
    for _, s in kisiler.iterrows():
        p = tok.encode(persona_yaz(s, gruplar.get(s["kisi"], gecmis.iloc[:0])).strip() or "Nothing is known.")
        idler += [bas + p + q for q in sorular]
        isaret += [[0] * len(bas) + [1] * len(p) + [0] * len(q) for q in sorular]
    olasilik = evet_olasiligi(model, yesno, idler, isaret)
    del model
    torch.cuda.empty_cache()
    izgara = pd.MultiIndex.from_product([list(kisiler["kisi"]), kategoriler], names=["kisi", "kategori"])
    return izgara.to_frame(index=False).assign(olasilik=olasilik)
