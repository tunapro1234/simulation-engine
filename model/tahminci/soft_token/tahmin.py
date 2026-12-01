"""Soft-token predictor: the person's recent purchase counts become ONE learned virtual token in front of the question
"will this customer buy in category X?" asked to a frozen base model (Qwen3-1.7B-Base); P(yes) = sigmoid(logit(" Yes") - logit(" No")).
u = log1p(counts in the 20 categories + total, last PENCERE days); a zero-initialised Linear(21 -> d_model) turns u into the
token. Only that projector is trained, with BCE on history labels (fake cutoff = kesim - donem_gun, label = bought in the
next donem_gun days), on `acik` persons only; then every person is predicted at the real cutoff.
Input: veri (kisiler, gecmis, kategoriler, kesim, donem_gun; hedef is never read), persona_yaz (unused).
takas=True (used by soft_token_takas) gives each person another person's u at prediction time (fixed derangement, seed 0).
Output: person × category grid, columns kisi, kategori, olasilik."""
import numpy as np
import pandas as pd
import torch
from model.tahminci.lightgbm.tahmin import aldi_mi
from model.tahminci.sayilar_metin.tahmin import model_yukle, sayilar, soru

DEVIR = 2      # epochs over (acik person, category) pairs
HIZ = 1e-3     # Adam learning rate
PARTI = 64     # persons per step (one category per step, so no padding is needed)
ARA = "\nThe token above summarises an Amazon customer's recent purchases.\n"


def vektor(veri, kisiler, kesim) -> torch.Tensor:
    return torch.tensor(np.log1p(sayilar(veri["gecmis"], kisiler, list(veri["kategoriler"]), kesim).to_numpy(float)),
                        dtype=torch.float32, device="cuda")


def evet_logit(model, yesno, gomulu_soru, proj, u):
    """gomulu_soru: embeddings of one category's text (L, d). The virtual token goes first; returns logit(Yes) - logit(No)."""
    jeton = proj(u).to(torch.bfloat16)[:, None, :]
    x = torch.cat([jeton, gomulu_soru.expand(len(u), -1, -1)], 1)
    lg = model(inputs_embeds=x, logits_to_keep=1).logits[:, -1].float()
    return lg[:, yesno[0]] - lg[:, yesno[1]]


def egit(model, yesno, gomulu, U, Y):
    """Trains the projector: U (n, 21) person vectors, Y (n, 20) 0/1 labels, gomulu = list of 20 question embeddings."""
    torch.manual_seed(0)
    proj = torch.nn.Linear(U.shape[1], model.config.hidden_size).cuda()
    torch.nn.init.zeros_(proj.weight)
    torch.nn.init.zeros_(proj.bias)
    opt = torch.optim.Adam(proj.parameters(), lr=HIZ)
    adimlar = [(k, i) for k in range(Y.shape[1]) for i in range(0, len(U), PARTI)]
    for devir in range(DEVIR):
        toplam = 0.0
        for j in torch.randperm(len(adimlar)).tolist():
            k, i = adimlar[j]
            sira = torch.randperm(len(U), generator=torch.Generator().manual_seed(devir * 1000 + k))[i:i + PARTI]
            z = evet_logit(model, yesno, gomulu[k], proj, U[sira])
            kayip = torch.nn.functional.binary_cross_entropy_with_logits(z, Y[sira, k])
            opt.zero_grad()
            kayip.backward()
            opt.step()
            toplam += kayip.item()
        print(f"soft_token: epoch {devir + 1}/{DEVIR}, mean BCE {toplam / len(adimlar):.4f}")
    return proj


def tahmin(veri, persona_yaz=None, takas=False) -> pd.DataFrame:
    k = veri["kisiler"]
    kisiler, kategoriler = list(k["kisi"]), list(veri["kategoriler"])
    kesim, gun = veri["kesim"], veri["donem_gun"]
    sahte_kesim = kesim - pd.Timedelta(days=gun)
    model, tok, yesno = model_yukle()
    gomme = model.get_input_embeddings()
    gomulu = [gomme(torch.tensor(tok.encode(ARA + soru(c, kesim, gun)), device="cuda")) for c in kategoriler]

    # 1) Training on acik persons: u at the fake cutoff, label = bought in the next donem_gun days.
    egitim = list(k.loc[k["bolum"] == "acik", "kisi"]) if "bolum" in k else kisiler
    y = aldi_mi(veri["gecmis"], egitim, kategoriler, sahte_kesim, kesim)
    Y = torch.tensor(y.to_numpy(float).reshape(len(egitim), len(kategoriler)), dtype=torch.float32, device="cuda")
    proj = egit(model, yesno, gomulu, vektor(veri, egitim, sahte_kesim), Y)

    # 2) Prediction for everyone at the real cutoff (takas: person i gets the u of person kaynak[i]).
    U = vektor(veri, kisiler, kesim)
    if takas:
        p = np.random.default_rng(0).permutation(len(U))
        kaynak = np.empty(len(U), dtype=int)
        kaynak[p] = np.roll(p, -1)  # a cycle through a random order: nobody keeps their own u
        U = U[torch.as_tensor(kaynak, device="cuda")]
    P = np.zeros((len(kisiler), len(kategoriler)))
    with torch.no_grad():
        for j, g in enumerate(gomulu):
            for i in range(0, len(U), PARTI):
                P[i:i + PARTI, j] = torch.sigmoid(evet_logit(model, yesno, g, proj, U[i:i + PARTI])).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    izgara = pd.MultiIndex.from_product([kisiler, kategoriler], names=["kisi", "kategori"])
    return izgara.to_frame(index=False).assign(olasilik=P.ravel())
