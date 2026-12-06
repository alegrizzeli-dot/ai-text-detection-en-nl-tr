"""Stand-ins for the tests and for a dry run of notebook 05 on a CPU.

Builds (1) a small tokenizer, (2) two small Falcon models with random weights, and (3) an
invented dataset file with the same fields as dataset_v1.jsonl. All sentences below are
invented for testing; nothing here is thesis data, and the scores these models give mean
nothing. The stand-ins only let the code run end to end without a GPU.

Usage:  python make_tiny_models.py <output folder>
"""
import hashlib
import json
import os
import random
import sys

SENTENCES = {
    "en": [
        "The city council approved a new plan for the old harbour on Tuesday.",
        "\"We have waited ten years for this decision,\" said a local shop owner.",
        "Officials expect the first buildings to open in the spring of next year.",
        "A spokesperson for the ministry declined to comment on the reported costs.",
        "Residents of the northern district complained about noise during the night.",
        "The regional bank reported a profit of 3.5 million in the last quarter.",
        "Heavy rain closed two roads near the river, according to the police.",
        "The football club signed a young striker from the second division.",
        "Researchers at the university presented a study on air quality in schools.",
        "Farmers in the valley said the harvest was smaller than in 2019.",
        "The mayor promised more buses and a new bridge before the election.",
        "Tickets for the summer festival were sold out within a few hours.",
    ],
    "nl": [
        "De gemeenteraad keurde dinsdag een nieuw plan voor de oude haven goed.",
        "\"We wachten al tien jaar op dit besluit,\" zei een plaatselijke winkelier.",
        "Ambtenaren verwachten dat de eerste gebouwen volgend voorjaar opengaan.",
        "Een woordvoerder van het ministerie wilde niet reageren op de gemelde kosten.",
        "Bewoners van de noordelijke wijk klaagden over lawaai tijdens de nacht.",
        "De regionale bank meldde een winst van 3,5 miljoen in het laatste kwartaal.",
        "Door zware regen werden twee wegen bij de rivier afgesloten, aldus de politie.",
        "De voetbalclub contracteerde een jonge spits uit de tweede divisie.",
        "Onderzoekers van de universiteit presenteerden een studie over luchtkwaliteit op scholen.",
        "Boeren in het dal zeiden dat de oogst kleiner was dan in 2019.",
        "De burgemeester beloofde meer bussen en een nieuwe brug voor de verkiezingen.",
        "Kaarten voor het zomerfestival waren binnen een paar uur uitverkocht.",
    ],
    "tr": [
        "Belediye meclisi salı günü eski liman için yeni bir planı onayladı.",
        "\"Bu kararı on yıldır bekliyoruz,\" dedi mahalledeki bir dükkân sahibi.",
        "Yetkililer ilk binaların gelecek yılın baharında açılmasını bekliyor.",
        "Bakanlık sözcüsü bildirilen maliyetler hakkında yorum yapmaktan kaçındı.",
        "Kuzey mahallesinin sakinleri gece boyunca süren gürültüden şikâyet etti.",
        "Bölge bankası son çeyrekte 3,5 milyon kâr açıkladı.",
        "Polise göre şiddetli yağmur nehir yakınındaki iki yolu kapattı.",
        "Futbol kulübü ikinci ligden genç bir forvetle sözleşme imzaladı.",
        "Üniversitedeki araştırmacılar okullardaki hava kalitesi üzerine bir çalışma sundu.",
        "Vadideki çiftçiler hasadın 2019 yılına göre daha az olduğunu söyledi.",
        "Belediye başkanı seçimden önce daha fazla otobüs ve yeni bir köprü sözü verdi.",
        "Yaz festivalinin biletleri birkaç saat içinde tükendi.",
    ],
}
GENERATORS = ("gpt-4o-mini", "llama-3-8b-instruct")


def invented_text(language, rng, n_words):
    """Invented sentences in random order until the text has at least n_words words."""
    words, sentences = 0, []
    while words < n_words:
        s = rng.choice(SENTENCES[language])
        sentences.append(s)
        words += len(s.split())
    return " ".join(sentences)


def build_tokenizer(folder, vocab_size=520):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
    from transformers import PreTrainedTokenizerFast
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=True)
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<|endoftext|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    corpus = [s for sentences in SENTENCES.values() for s in sentences]
    tok.train_from_iterator(corpus, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>", model_max_length=2048)
    fast.save_pretrained(folder)
    return fast


def build_model(folder, vocab_size, seed):
    """A Falcon model with the layout switches of Falcon-7B, but tiny and with random weights."""
    import torch
    from transformers import FalconConfig, FalconForCausalLM
    torch.manual_seed(seed)
    config = FalconConfig(vocab_size=vocab_size, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                          multi_query=True, parallel_attn=True, bias=False, new_decoder_architecture=False,
                          alibi=False, bos_token_id=0, eos_token_id=0)
    model = FalconForCausalLM(config)
    with torch.no_grad():                      # make the predictions peaked, so that mistakes show in the numbers
        for p in model.parameters():
            p.mul_(4.0)
    model.eval()
    model.save_pretrained(folder)
    return model


def build_dataset(path, tokenizer, pairs_per_cell=4, seed=7):
    """An invented dataset with the fields of dataset_v1.jsonl: 3 languages x 2 generators x pairs."""
    rng = random.Random(seed)
    rows = []
    for language in ("en", "nl", "tr"):
        for generator in GENERATORS:
            for k in range(pairs_per_cell):
                pair_id = f"{language}_{generator.split('-')[0]}_{k:03d}"
                split = ("train", "train", "validation", "test")[k % 4]
                for label, suffix, writer in ((0, "_h", "human"), (1, "_a", generator)):
                    text = invented_text(language, rng, rng.randint(100, 230))
                    rows.append({
                        "text_id": pair_id + suffix, "pair_id": pair_id, "language": language, "label": label,
                        "generator": writer, "pair_generator": generator, "source": "invented", "split": split,
                        "n_words": len(text.split()), "n_words_before": len(text.split()), "was_cut": False,
                        "n_tokens_falcon": len(tokenizer(text)["input_ids"]), "text": text,
                    })
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(path, "rb") as f:
        return rows, hashlib.sha256(f.read()).hexdigest()


def build_all(folder, pairs_per_cell=4):
    os.makedirs(folder, exist_ok=True)
    tokenizer = build_tokenizer(os.path.join(folder, "tiny-observer"))
    tokenizer.save_pretrained(os.path.join(folder, "tiny-performer"))
    build_model(os.path.join(folder, "tiny-observer"), len(tokenizer), seed=1)
    build_model(os.path.join(folder, "tiny-performer"), len(tokenizer), seed=2)
    rows, digest = build_dataset(os.path.join(folder, "dataset_v1.jsonl"), tokenizer, pairs_per_cell)
    return {"observer": os.path.join(folder, "tiny-observer"), "performer": os.path.join(folder, "tiny-performer"),
            "dataset": os.path.join(folder, "dataset_v1.jsonl"), "sha256": digest, "n_texts": len(rows)}


if __name__ == "__main__":
    print(json.dumps(build_all(sys.argv[1]), indent=1))
