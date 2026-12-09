import os

os.environ.pop("GEMINI_API_KEY", None)  # uji jalur template (deterministik)

from fastapi.testclient import TestClient
from app import app, state


def post(client, **body):
    return client.post("/recommend", json=body)


def test_all():
    with TestClient(app) as c:
        rec = state["rec"]
        vocab = set(rec.vocab)

        # halaman utama
        assert c.get("/").status_code == 200

        # health & daftar produk
        health = c.get("/health").json()
        assert health["status"] == "ok"
        assert health["n_products"] == len(rec.vocab)
        assert health["features"] == ["cart"]
        assert health["genai"] == "template-only"

        products = c.get("/products").json()["products"]
        assert products == rec.vocab
        assert {"brownies kecil", "mangga", "mie mentai"} <= set(products)

        # contoh utama: brownies kecil
        r = post(c, cart=["brownies kecil"])
        assert r.status_code == 200, r.text
        j = r.json()
        recs = j["recommendations"]
        names = [x["product"] for x in recs]
        scores = [x["score"] for x in recs]
        assert j["cart"] == ["brownies kecil"]
        assert len(names) == rec.k and len(set(names)) == rec.k
        assert [x["rank"] for x in recs] == list(range(1, rec.k + 1))
        assert scores == sorted(scores, reverse=True)
        assert all(n in vocab for n in names), names
        assert "brownies kecil" not in names  # tidak menawarkan yang sudah dibeli
        assert j["ignored_items"] == []
        assert j["offer_source"] == "template" and names[0] in j["offer"]
        print(names, "|", j["offer"])

        # normalisasi input: huruf besar, spasi, underscore, produk tak dikenal
        r = post(c, cart=["Brownies_Kecil", "  PANGSIT ", "produk-tidak-ada"])
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["cart"] == ["brownies kecil", "pangsit"]
        assert j["ignored_items"] == ["produk-tidak-ada"]
        assert not {"brownies kecil", "pangsit"} & {x["product"] for x in j["recommendations"]}

        # use_genai=False
        r = post(c, cart=["mangga"], use_genai=False)
        assert r.status_code == 200, r.text
        j = r.json()
        assert j["offer_source"] == "template"
        assert "mangga" not in [x["product"] for x in j["recommendations"]]

        # error handling
        assert post(c, cart=["produk-tidak-ada"]).status_code == 422  # semua tak dikenal
        assert post(c, cart=[]).status_code == 422                    # keranjang kosong
        assert post(c).status_code == 422                             # field cart tidak ada
    print("SEMUA TES LULUS")


if __name__ == "__main__":
    test_all()
