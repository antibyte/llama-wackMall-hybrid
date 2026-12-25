# DFlash-Entwuerfe enden bei geringer Sicherheit: Qwen3.6 +5 %, Clover +4 %, vom 2026-12-25

Anlass war NeuralSplice (Entwurfslaenge pro Runde aus Kosten und Trefferquote). Dabei fiel auf: `LLAMA_DFLASH_ADAPTIVE=1` schaltet sich ab, sobald `ngram-mod` mitlaeuft, also in den Rezepten Qwen3.6, Macaq und Clover seit dem 2026-10-27.

- **Zeitfenster-Regler mit ngram-mod: kein Gewinn.** Testweise so geaendert, dass er nur die DFlash-Entwuerfe begrenzt und Kopier-Runden nicht misst. Qwen3.6 fest 4: 48,6 / 49,5 t/s, geregelt 49,2 / 49,0. 32 Token je Laenge sind zu wenig, dieselbe Aufgabe wurde in zwei Laeufen verschieden eingestuft. Nicht uebernommen.
- **Kosten je Runde** (Qwen3.6, Clover aehnlich): 0 bis 4 Entwurfstoken 31 / 43 / 50 / 59 / 64 ms. Wechselnde Laengen kosten nichts extra.
- **Die Wahrscheinlichkeit des Entwurfsmodells stimmt.** Qwen3.6, 1622 Positionen: unter 0,3 treffen 16 %, 0,5-0,7 51 %, 0,85-0,95 92 %, ueber 0,99 100 %. Bisher zaehlte sie nur beim ersten Token, danach wurde immer bis `n_max` aufgefuellt.
- **`LLAMA_SPEC_DFLASH_CHAIN_P_MIN` (Default 0 = aus):** Der Entwurf endet vor dem Token, mit dem das Produkt der Wahrscheinlichkeiten unter den Wert faellt.

Rezept auf eigenem Port, sechs Aufgaben (Prosa, Erklaerung, Python, HTML, Datei bearbeiten, Denken) zu 450 Token, je zwei Laeufe in gespiegelter Reihenfolge, Profil Performance:

| Modell | ohne | mit | Wert |
|---|---:|---:|---|
| Qwen3.6 hybrid, greedy | 47,95 | 50,24 (+4,8 %) | 0,5, n_max 4 |
| Qwen3.6 hybrid, Temperatur 0,7 | 46,37 | 48,96 (+5,6 %) | 0,5, n_max 4 |
| Clover | 44,23 | 45,82 (+3,6 %) | 0,5, n_max 4 |
| Qwen3.6 Macaq | 48,17 | 48,26 (+0,2 %) | 0,5, n_max 4 |
| LFM3-1.7B (DFlash2) | 185,3 | 188,5 (+1,7 %) | 0,4, n_max 3 |

Laengere Entwuerfe lohnen auch mit der Regel nicht: Qwen3.6 mit n_max 6 48,28 und mit n_max 8 45,39 t/s, LFM3 mit n_max 5 187,8 t/s.

# LFM3-1.7B mit DFlash2: 138 -> 189 Tokens/s, und ein Rundungsfehler auf der GPU, vom 2026-12-25

Ryzen 7 4800H, GTX 1660 Ti (Speicher 6000 MHz), Profil Performance. LFM3-1.7B-QAD-Q4_0, Drafter Q8_0, Denken an, 16k Kontext, zehn Aufgaben mit je 300 Tokens. Original: llama.cpp v1.2.0, dort mit vier Entwurfstokens (sein bester Wert). Fork: drei Entwurfstokens, je zwei Durchgaenge.

| Tokens/s | Original | Original + Drafter | Fork | Fork + Drafter |
|---|---:|---:|---:|---:|
| Temperatur 0,1, Strafe 1,1 (Vorgabe des Herstellers) | 138 | 134 | 141 | 189 |
| Temperatur 0,1 ohne Strafe | 151 | 158 | 160 | 236 |
| Temperatur 1,0 ohne Strafe | 151 | 139 | 159 | 211 |
| Antwort nach 6k / 15k Tokens | 136 / 121 | 147 / 118 | 152 / 142 | 239 / 220 |
| Eingabe 6k / 15k | 667 / 586 | 651 / 575 | 2430 / 2095 | 2085 / 1844 |
| vier Anfragen gleichzeitig (Summe, Strafe 1,1) | 254 | | 275 | 221 |

- **Modell:** `src/models/lfm3.cpp`. Faltung und FFN teilt es sich mit LFM2 (`src/models/lfm-base.cpp`), dessen Graph gleich bleibt. Der CUDA-Kernel der Faltung kann jetzt auch Breite 7. Nicht dabei: die Entscheidungsmodelle (d1), Bild, Ton und der Konverter.
- **Schalter:** die aus dem Rezept `lfm2.5-1.2b` (`GGML_CUDA_CONV_CONCAT_FUSION`, `GGML_CUDA_Q8_1_REUSE` mit vier Plaetzen, `GGML_CUDA_MMVQ_EPI_*`, `GGML_CUDA_NORM_*` und so weiter). +2,7 % ohne, +3,7 % mit Drafter, gleicher Text.
- **Entwurfslaenge:** 2 / 3 / 4 / 5 / 6 / 7 / 8 Tokens geben 234 / 257 / 243 / 238 / 224 / 216 / 150 Tokens/s (drei Aufgaben, ohne Strafe). Ab acht Entwurfstokens nimmt das Produkt den Weg fuer grosse Bloecke, die Empfehlung des Herstellers (15) lohnt hier nicht.
- **Vier Anfragen gleichzeitig:** der Drafter bremst, das Buendeln der Anfragen bringt mehr.
- **Rundungsfehler behoben (alle Modelle auf der GPU):** Kernel mit vorzeichenlosen Gewichten (Q4_0, Q4_K, Q5_K, Q2_K) ziehen die Summe der Eingabe wieder ab. Der Fork nahm die Summe der ungerundeten Werte, das Produkt rechnet aber mit gerundeten. Upstream hat das am 2026-11-03 behoben (#31247), im Fork steckte es an fuenf Stellen: `quantize_q8_1`, `quantize_mmq_q8_1`, die Norm mit q8_1-Kopie, der schmale Matvec und die Hyper-Connections. Mittlere KLD von LFM3 gegen das Original auf der GPU 0,0085 -> 0,0017 (Original CPU gegen GPU: 0,0012). LFM2.5-1.2B Q4_K_M gegen die CPU 0,0048 -> 0,0027 (Original: 0,0028). Kein Tempoverlust (LFM2.5 277 -> 277). Texte bei Temperatur 0 aendern sich dadurch bei allen diesen Modellen leicht.
- **Funktion ueber den Server, mit und ohne Drafter:** Werkzeuge 4/4, JSON nach Schema richtig, Angabe in 14k Tokens gefunden, Folgefragen lesen nur 20 neue Tokens. Der Text mit Drafter weicht nur ab, wo zwei Woerter fast gleich wahrscheinlich sind (Abstand hoechstens 2,2 Prozentpunkte).
- **Fallstrick:** LFM3-Dateien bringen die Strafe 1,1 mit, auch fuer Temperatur 0. Sie kostet 11 % (160 -> 141).

# Dory 2.0 4B: Antwort von 46 auf 53 Tokens/s, 516 statt 1621 Kernel je Token, vom 2026-12-24

Ryzen 7 4800H, GTX 1660 Ti (Speicher 6000 MHz), Profil Performance. Q6_K, 2 Schleifen, 64k Kontext, Wortauswahl mit Temperatur 1,0. Alter und neuer Build im Wechsel, je zwei Durchgaenge.

| Tokens/s | bisher | neu | |
|---|---:|---:|---:|
| Antwort, kurzer Chat | 46,2 | 53,2 | +15 % |
| Antwort nach 5,3k Tokens | 42,7 | 51,0 | +19 % |
| Antwort nach 14,2k Tokens | 37,8 | 47,9 | +27 % |
| Antwort nach 58k Tokens (neu: ein Lauf mit 56k, bisher: aus der ersten Fassung) | 25 | 37,4 | +50 % |
| Eingabe 5,3k / 14,2k | 614 / 565 | 628 / 576 | +2 % |

Bis auf `GGML_CUDA_FA_VEC_GQA` aendert nichts davon das Ergebnis: die fuenf besten Wahrscheinlichkeiten von 200 Tokens sind nach kurzer Eingabe und nach 5,3k Tokens bis aufs letzte Bit gleich. Alle CUDA-Schalter haben den Standard 0.

- **`LLAMA_DORY2_JOIN_ROWS`** (Standard 1): v, k, q, beta, alpha und das Ausgangs-Gate einer Schicht liegen im GPU-Speicher direkt hintereinander. Ein Token liest sie als eine Matrix, also ein Produkt statt sechs. Kein zusaetzlicher Speicher. Mit LoRA oder anderem Puffertyp rechnet der Graph sie einzeln.
- **`GGML_CUDA_GDN_STEP_FUSION`:** ein Kernel je Delta-Net-Schicht macht alles zwischen Projektion und `gated_delta_net`: Norm von q und k, Sigmoid, Softplus, Auffuellen, Kopie von v.
- **`GGML_CUDA_NORM_GATE_FUSION`, `GGML_CUDA_NORM_SHIFT_FUSION`:** `rms_norm(x * silu(g)) * w` und `rms_norm(x) * w + shift` in einem Kernel, dazu die q8_1-Kopie fuer das naechste Produkt.
- **`GGML_CUDA_MMVQ_EPI_SCALE_ADD`, `GGML_CUDA_MMVQ_EPI_RELU_SQR`:** das Produkt skaliert und addiert sein Ergebnis selbst oder rechnet `relu(x)^2`.
- **`GGML_CUDA_MMVQ_NARROW`:** eigener Kernel fuer Q6_K-Matrizen mit 256 oder 512 Spalten (Rueckweg der Adapter, 62 je Token). Er quantisiert den kurzen Eingang selbst.
- **`GGML_CUDA_NORM_SPLIT`:** die Norm einer Zeile laeuft auf drei statt einem SM, 6,4 -> 4,4 us, 111 mal je Token.
- **`GGML_CUDA_MMVQ_Q6_K_NCOLS1_ROWS4_MIN=4096`:** grosse Matrizen nehmen vier Zeilen je Block, kleine weiter zwei. +1,5 %. Vier Zeilen ueberall bremsen die kleinen.
- **`GGML_CUDA_FA_VEC_GQA`** packt jetzt auch F16-Masken mit drei Anfrage-Koepfen je K/V-Kopf. Der Kachel-Kernel kann nur Zweierpotenzen und las K und V dreimal. +5 % nach 5k, +12 % nach 14k Tokens. Gerundet wird anders, der Fehler gegen die CPU ist 10 bis 20 % kleiner als vorher.
- **`LLAMA_SAMPLER_TOP_K_PREFILTER`** (Standard 1, alle Modelle): beginnt die Auswahl mit Top-K, kommen nur Tokens in die Kandidatenliste, die Top-K auch nehmen kann. Pause zwischen zwei Tokens 0,55 -> 0,38 ms bei 131072 Tokens Vokabular. Mit Grammatik vor der Auswahl oder erzwungenem Token gilt weiter die ganze Liste.
- **`get_has_shift()`** sah vor jedem Token alle Zellen des Zwischenspeichers durch, bei 64k Kontext messbar. Jetzt nur noch, wenn es eine Verschiebung gibt.
- **Eingaben laenger halten:** ein Kernel, der fruehere Knoten uebernimmt, liest deren Eingaben spaeter als im Graphen steht. `ggml_cuda_graph_keep_until` traegt sie vor der Speicherplanung als unbenutzte Quelle ein, sonst liegt dort schon ein anderes Ergebnis.
- **Fehler dabei gefunden:** `GGML_CUDA_MMVQ_EPI_BIAS_SUM` laesst eine Kette von Additionen weg, der schmale Kernel uebernahm danach denselben Knoten und las die fehlende Summe. Der volle Lauf von `test-backend-ops` mit den Schaltern des Rezepts fand das, ohne Schalter waere es nicht aufgefallen.
- **Was jetzt begrenzt:** die Produkte lesen mit 245 bis 268 von 288 GB/s, die Attention mit 237 GB/s. 50 Tokens/s halten bis etwa 8k Tokens im Chat.
- **Funktion ueber den Server:** Werkzeuge 4/4, JSON-Ausgabe richtig, drei von drei Angaben in 10k und in 46k Tokens (ein Lauf). Gleicher Text mit und ohne Vorfilter. Grafikspeicher bei 64k Kontext 5386 MiB.
- **NemoChonk** mit diesem Stand, je zwei Laeufe: Eingabe 3,9k 116 -> 118, Antwort 16,0 bis 20,8 -> 17,1 bis 20,8 Tokens/s.
- **Verworfen:** Wortauswahl auf der GPU (51,1 gegen 51,8), eine Zeile je Block (44,2), q8_0 fuer den KV (nicht schneller als f16 mit `GGML_CUDA_FA_VEC_GQA`).

## Defekte Speicherzelle auf dieser GTX 1660 Ti, gesperrt am 2026-12-25

Dieselbe Anfrage gab zu zufaelligen Zeiten eines von zwei Ergebnissen, auch im alten Build. In `blk.20.ffn_up.weight` wurde im Betrieb aus 0x95 ein 0x91. Zweite Pruefung mit eigenem Speichertest, Speichertakt 6000 MHz, Offset 0:

- **Eine Stelle:** Bit 2 eines Wortes verliert seine 1, sonst kein Fehler in 5,6 GB. Das passiert erst ab etwa 67 Grad, bei 58 bis 65 Grad nie, mit jedem Grad mehr oefter.
- **Es ist der Speicher, nicht die Adresse im Programm:** liegen dieselben 2-MiB-Bloecke in anderer Reihenfolge, wandert der Fehler mit seinem Block mit (68 und 78 Fehler). Alle 146 standen auch beim Nachlesen durch die CPU noch falsch da.
- **Physische Adresse 0x55e36a44:** alles belegen, den Fehler abwarten, nur diesen Block freigeben und den Treiber nach der neu freien Seite fragen.
- **`GGML_CUDA_BAD_MEMORY=0x55e36a44`** (Standard leer, mehrere mit Komma): belegt vor der ersten CUDA-Anforderung die 64-KiB-Seite jeder Adresse ueber den NVIDIA-Kerneltreiber. CUDA selbst kann keine physische Seite waehlen, der Kerneltreiber erlaubt es auch ohne Root. Gilt fuer die erste Karte unter Linux. agollm haelt die Seite selbst, dort braucht kein Rezept den Schalter.
- **Gegenprobe:** Speichertest im Wechsel, ohne Sperre 47 und 476 Fehler bei hoechstens 69 und 72 Grad, mit Sperre zweimal 0 bei 71 und 74 Grad. Dory 2, dieselbe Anfrage mehrmals mit den fuenf besten Wahrscheinlichkeiten von 200 Tokens: ohne Sperre AAAABBBBB, mit Sperre zwoelfmal A, unter agollm zehnmal A.

# Dory 2.0 4B: neue Architektur, Delta-Net-Kernel mit vier Spalten je Warp, vom 2026-12-24

Ryzen 7 4800H, GTX 1660 Ti, Profil Performance. Datei: aus NVIDIAs BF16 selbst auf Q6_K gebracht (3,2 GiB). 14 Eingabeschichten, 24 gemeinsame Schichten mit `num_loops` Durchlaeufen (Standard hier 2), 14 Ausgabeschichten. Port von llama.cpp PR 32766.

| Pruefung | Ergebnis |
|---|---|
| BF16 gegen den unveraenderten PR, CPU, 1 / 2 / 4 Schleifen | KLD 0,00006 / 0,00007 / 0,00008 |
| Q6_K auf der GPU gegen BF16, 2 Schleifen | KLD 0,0048 |
| Deutsche Aufgaben, Werkzeug-Szenarien (je ein Lauf) | 7/8, 15/18 |
| Grafikspeicher, `per_loop` | 48k 4918 MiB, 64k 5510 MiB, 72k zu gross |
| Grafikspeicher, `last_loop` | 64k 4742 MiB, 96k 5542 MiB, 112k zu gross |

| 2 Schleifen, Q6_K, greedy | Eingabe 4,3k | Eingabe 11,7k | Antwort kurz | nach 4,3k | nach 11,7k |
|---|---|---|---|---|---|
| Fassung wie im PR | 442 | 422 | 38,0 | 36,3 | 33,2 |
| Neuer Delta-Net-Weg, feste Schleifenwerte | 623 | 583 | 43,9 | 41,7 | 37,7 |
| dazu die Fusionen aus dem Rezept von ling-tiny | 628 | 588 | 46,2 | 43,6 | 39,3 |

Der Text ist in allen drei Zeilen gleich.

- **Schmaler Zustand:** `ggml_gated_delta_net` nimmt jetzt Zustaende mit S_k x S_v an. Der PR fuellt die Werte auf S_k auf, bei Dory 2 (64 x 32) und NemoChonk (128 x 64) rechnet das doppelt so viele Spalten wie noetig.
- **`ggml_gated_delta_net_set_out_stride(n)`:** Modelle mit mehreren Householder-Schritten je Token lesen nur die Ausgabe des letzten Schritts, die anderen werden nicht mehr berechnet.
- **`ggml_gated_delta_net_set_interleaved`:** benachbarte v-Koepfe teilen sich einen q- und k-Kopf. Damit entfaellt das Wiederholen von q und k im Graphen.
- **`GGML_CUDA_GDN_SEGMENTS`** (Standard 1): vier Spalten je Warp, Zugriffe als float4. 0 nimmt fuer quadratische Zustaende den alten Kernel. Schmale Zustaende und `interleaved` laufen nur im neuen Kernel und auf der CPU, die anderen Backends lehnen sie ab.
- **NemoChonk** nutzt denselben Weg: Eingabe 4,0k Tokens 62 -> 112 Tokens/s (zwei Durchgaenge im Wechsel, gleiche Lesemenge von der SSD), Antwort gleich schnell. Die Wahrscheinlichkeiten schwanken in beiden Builds gleich stark mit dem Hot-Set. Ueber agollm: 112 Tokens/s bei 3,8k und 122 bei 22,9k (vorher 63 und 68), drei von drei Angaben gefunden.
- **`LLAMA_DORY2_STATIC_COND`** (Standard 1): die Schleifenwerte haengen nur von der Schleifennummer ab und werden beim Laden einmal berechnet, Antwort +12 %. Mit LoRA rechnet der Graph sie weiter selbst.
- **Was die Antwort begrenzt:** 17,2 von 22,6 ms je Token sind Matrix-Vektor-Produkte, 76 Schichtdurchlaeufe lesen rund 5 GB je Token. Das ist die Speicherbandbreite der Karte.
- **3 Schleifen:** 35,6 statt 46,2 Tokens/s, Eingabe 475 statt 628. NVIDIA empfiehlt 2.
- **Lange Texte, fuenf Angaben, ohne Denken:** 58k Tokens 5/5 in beiden Modi, wenn jede Frage fuer sich steht. Als Folgefragen bei 40k 14/15 (`per_loop`) und 13/15 (`last_loop`), bei 58k 2/5 und 5/5. Ohne Zwischenspeicher kommt dieselbe falsche Antwort, es liegt also nicht am Zwischenspeicher.
- **Denkgrenze:** mit 4000 Tokens brach ein Werkzeug-Szenario im Denken ab, das Rezept nimmt 8192.
- Der volle Lauf von `test-llama-archs` bricht bei `qwen4exp` ab, weil dem Testfall Werte fehlen. Einzeln scheitern ausserdem bailingmoe3, dory, inkling2, kolibri1, minicpm5_moe, minimax-m3 und sensenova_loop, alle auch ohne diese Aenderungen.

# NemoChonk-Nano-95B (Mistral 5 Nano Preview): neue Architektur, vom 2026-12-23

Ryzen 7 4800H, GTX 1660 Ti, 30 GB RAM, Profil Performance. Datei: unsloth UD-Q3_K_XL, 46,5 GiB, groesser als der RAM. 95B Parameter, 6,7B aktiv: 32 Delta-Net-Schichten mit drei Householder-Schritten je Token, 8 Schichten mit Sparse Attention, 28 latente MoE-Schichten (512 Experten, 10 aktiv, ohne Gate-Matrix). Nur Text, kein MTP.

| Pruefung | Ergebnis |
|---|---|
| Gegen das originale llama.cpp, 3 x 512 Tokens | PPL 13,80 gegen 13,78, KLD 0,0053, gleiche erste Wahl 96,9 % |
| Gegen das originale llama.cpp, 4096 Tokens (Sparse Attention aktiv) | PPL 4,64 gegen 4,66, KLD 0,0036, gleiche erste Wahl 97,2 % |
| Tokenizer `tekken-num3` gegen tiktoken, 330k Tokens | gleich |
| Deutsche Aufgaben, Werkzeug-Szenarien, 3 Fakten in 25,5k Tokens | 8/8, 18/18, 3/3 (je ein Lauf) |
| Antwort (16 heisse Experten je Schicht) | 18 bis 23 Tokens/s, 18 bis 20 nach 26k Tokens |
| Eingabe | 63 Tokens/s bei 4k, 68 bei 26k Tokens |

- **Experten ohne Gate** laufen im vorhandenen Weg fuer kalte Experten: `GGML_MOE_COLD_ACT_RELU_SQR`, die Up-Matrix steht auch an der Stelle der Gate-Matrix.
- **`LLAMA_NEMOCHONK_SPARSE_QCHUNK=N`** (Standard 0 = aus): Bewertung, Top-K, Maske und Attention je N Anfragen, wie `LLAMA_KOLIBRI1_SPARSE_QCHUNK`.
- **`LLAMA_NEMOCHONK_GDP_CHUNK=N`** (Standard 0 = aus): die Delta-Net-Schichten rechnen einen Eingabeblock in Stuecken von N Tokens und geben beide Zustaende weiter. Beide mit 256: groessere Bloecke passen neben den Platz fuer einen Experten-Tensor, KLD unveraendert.
- **`LLAMA_EXPERT_VRAM_RESERVE_MIB=425` mit Bloecken von 1792:** mit 250 und 2048 waren es 18 heisse Experten und 76 Tokens/s Eingabe, es blieben aber nur 60 MiB frei. Der Server brach im Betrieb bei der zweiten Anfrage mit vollem GPU-Speicher ab. Jetzt bleiben mindestens 135 MiB frei.
- **Grenze bei der Eingabe:** ein Experten-Tensor ist 816 MiB gross. Es passt nur ein Platz zum Vorladen, die GPU wartet auf die SSD.
- **64k Kontext** startet mit Bloecken von 1536 und antwortet gleich schnell, die Bloecke werden im Betrieb aber halbiert (44 Tokens/s). Beide Schalter auf 64 aendern daran nichts.
- **JSON-Ausgabe mit Werkzeugen in der Anfrage:** der Mistral-3-Weg in `common/chat.cpp` baute dafuer eine leere Grammatik, der Server antwortete mit 400. Die Grammatik des Antwortformats beginnt jetzt sofort.
- **Jinja:** `x if y else -1` war fuer den Lexer eine Subtraktion, die Vorlage des Modells liess sich nicht laden.
- `llama-perplexity` braucht hier 1 MiB GPU-Speicher je Token fuer die Ausgabewerte (Vokabular 262144). Das ist kein Bedarf des Servers.

# Die Schalter der letzten Runden bei elf weiteren MoE-Modellen, Zahlenueberlauf in Q4_K und Q5_K behoben, vom 2026-12-23

Ryzen 7 4800H, GTX 1660 Ti, 30 GB RAM. Profil Performance mit Turbo, greedy, warmer Dateicache, 6 Prompts x 120 Tokens, Eingabe 4,1k Tokens. "Bisher" ist das jeweilige agollm-Rezept mit seinem Build, "Neu" dieser Stand mit dem fertigen Rezept.

| Modell | Antwort bisher | Antwort neu | Eingabe 4,1k bisher | Eingabe 4,1k neu |
|---|---:|---:|---:|---:|
| Sage A1.5 | 33,7 | 47,6 | 440 | 534 |
| Nex N2.5 | 37,2 | 51,9 | 464 | 496 |
| Holo4 | 37,2 | 45,2 | 473 | 476 |
| LFM2.5-24B | 39,6 | 49,6 | 101 | 617 |
| Flint v1.1 | 39,4 | 48,1 | 115 | 494 |
| MiniCPM5-15B | 50,0 | 63,5 | 150 | 731 |
| Mellum 2.1 Instruct | 58,9 | 70,3 | 463 | 476 |
| Qwen3.6 MACaQ | 37,0 | 44,2 | 343 | 444 |
| Clover | 32,9 | 37,9 | 348 | 541 |
| MiniCPM-V 4.7 | 41,2 | 47,3 | 391 | 289 |
| Qwen3.6 | 41,1 | 46,5 | 55 bis 420 | 521 |

- **Mitlaufende heisse Experten** (`LLAMA_EXPERT_PROMPT_REPLAN`, `LLAMA_EXPERT_DECODE_REPLAN_*`) brauchen `LLAMA_EXPERT_WARM_SLOTS=0`. Mit warmen Plaetzen bleiben sie aus, im Log steht dann nur "needs the static fixed tier".
- **Verliehener Speicher** (`LLAMA_EXPERT_LEND_PARTIAL`, `_COMPUTE`, `_KV`): ohne `LLAMA_EXPERT_S` waehlt die Automatik bei kurzem Chat bis zu 49 statt 20 bis 24 heisse Experten je Schicht (Sage, Nex, Holo4). `LLAMA_EXPERT_VRAM_RESERVE_MIB=500` reicht, Modelle mit Entwurfsmodell (DFlash, MTP) brauchen 1000, sonst laedt der Entwurf nicht.
- **Eingaben auf der GPU** (`LLAMA_ARG_CPU_MOE=1`, `GGML_OP_OFFLOAD_MIN_BATCH=64`, `GGML_SCHED_PREFETCH_EXPERTS=3`, Bloecke von 2048) bei MiniCPM5-15B, LFM2.5-24B und Flint.
- Der Build vom 2026-12-05 hat bei Qwen3.6 nach einigen Unterhaltungen bei 4k Tokens keinen GPU-Speicher mehr und liest dann mit 55 Tokens/s. Hier tritt das nicht auf.
- Kein Gewinn: Qwen4, Ling 3 flash, Inkling 2 (schon ausgereizt) und Modelle, die ganz auf der GPU liegen (0 bis 4 %). Hy-MT2 waere 39 % schneller, eine von zwei Testuebersetzungen wurde aber schlechter, deshalb unveraendert.

## KVFlash aus: nach langen Texten zwei- bis siebenmal so schnell

KVFlash haelt nur einen Teil des KV-Speichers auf der GPU und liest den Rest aus dem RAM. Das war noetig, solange der KV-Speicher den heissen Experten fest Platz wegnahm. Mit `LLAMA_EXPERT_LEND_KV=1` nutzen die Experten seine freien Zellen, der ganze KV-Speicher passt also wieder auf die GPU. Text mit 60k Tokens, danach die Antwort, Tokens/s:

| Modell, KV | Antwort mit KVFlash | Antwort ohne | Eingabe mit | Eingabe ohne |
|---|---:|---:|---:|---:|
| Sage A1.5, f16 | 5,1 | 35,0 | 329 | 363 |
| Nex N2.5, f16 | 5,2 | 33,7 | 328 | 361 |
| Qwen3.6, q8_0 | 14,2 | 28,1 | 299 | 335 |
| Qwen3.6 MACaQ, q8_0 | 14,3 | 28,7 | 280 | 305 |
| Clover, q8_0 | 12,2 | 26,9 | 306 | 344 |
| MiniCPM-V 4.7, q4_0, 262k Kontext | 38,9 | 25,1 | 364 | 230 |

- Alle sechs finden im Text drei von drei versteckten Angaben. MiniCPM-V fand mit KVFlash nur eine: Dort lief ein Fenster ueber die letzten 8192 Tokens, der Anfang war weg. Deshalb ist es ohne KVFlash richtig, obwohl langsamer.
- Die drei Modelle mit Entwurfsmodell nehmen q8_0. Mit f16 bleiben nur 15 statt 24 heisse Experten je Schicht, 4k Tokens lesen sich dann mit 340 statt 522 Tokens/s, und bei MACaQ passt der Rechenpuffer nicht mehr. Kurze Antworten sind gleich schnell (Qwen3.6: 47,4 mit f16, 45,7 mit q8_0, 48,0 mit KVFlash).
- Sage bleibt bei f16: mit q8_0 27 statt 36 Tokens/s nach 60k Tokens.
- MiniCPM-V liest in Bloecken von 1536. 2048 braucht bei 262k Kontext einen Rechenpuffer von 1780 MiB, der nicht passt, 1792 waere kaum schneller (304 statt 298) und liesse 44 MiB Luft.

## Zahlenueberlauf: Flint antwortete nach Eingaben auf der GPU mit "////"

Der CUDA-Matrixkernel (MMQ) haelt fuer Q4_0, Q4_1, Q5_1, Q4_K, Q5_K, IQ1_S und Q2_K je 32 Eingabewerte (Q2_K: 16) deren Summe als 16-Bit-Gleitkommazahl. Ueber 65504 wird daraus unendlich und das Ergebnis NaN. Die letzte Schicht von Flint (`blk.46.ffn_down_exps`, Q5_K) bekommt so grosse Eingaben. Q3_K, Q6_K, Q8_0 und die uebrigen Formate speichern keine Summe und sind nicht betroffen, die CPU auch nicht.

Jetzt speichert der Kernel ein Paar aus Skala und Summe, das nicht passt, durch 65536 geteilt und mit negativer Skala. Die Skala ist sonst nie negativ, das Vorzeichen reicht also als Kennzeichen. Alle anderen Eingaben bleiben bitgleich (66 Faelle verglichen, mit und ohne Experten). Die zusaetzliche Abfrage kostet rund 1 % beim Lesen (Sage 474,7 -> 469,2 Tokens/s).

`test-mmq-large-values` (neu) prueft zwoelf Formate mit Werten bis 3 Millionen gegen die exakte Rechnung. Vorher scheiterten 20 von 60 Faellen.

Flint liest damit 4,1k Tokens mit 494 und 57k Tokens mit 279 Tokens/s (bisher 115) und findet dort drei von drei versteckten Angaben.

Der Kernel fuer einzelne Tokens (MMVQ) nutzt dieselbe Summe nur bei Q4_0, Q4_1, Q5_0, Q5_1 und IQ1_S. Dort ist die Grenze noch da. Flint nutzt in den betroffenen Schichten Q4_K und Q5_K.

## Geprueft

- Alle elf Modelle: Werkzeugaufruf und Antwort darauf, Rechnen, Text mit 26k bis 60k Tokens und versteckten Angaben, danach 4k Tokens, kein Speicherfehler. Holo4 zusaetzlich mit einem Bild. Mellum findet zwei von drei Angaben, woertlich dieselbe Antwort wie mit dem alten Rezept. LFM2.5 findet bei 26k Tokens drei von drei, bei 58k keine, dort nennt es stattdessen einen anderen Code aus dem Text.
- `test-mmq-large-values` und `test-queue-ahead-free` laufen durch, `test-backend-ops` auf CUDA fuer `MUL_MAT` (1181) und `MUL_MAT_ID` (865) ohne Fehler.
- Neun von 74 Tests scheitern in der Suite. Sechs davon wie bisher (fehlende Modell- und Vokabulardateien, `jinja2`, `test-quantize-fns`), dazu `test-quantize-perf` (Typ ohne CPU-Kernel, bekannt), `test-llama-archs` (Meta-Backend mit qwen3next, mit der alten CUDA-Bibliothek an derselben Stelle) und `test-backend-ops` (nach 400 s nicht fertig, zwei `SET_ROWS` mit Q4_0 knapp ueber der Toleranz, einzeln mit beiden Bibliotheken in Ordnung).
- Zeigt `DISPLAY` auf eine abgebrochene SSH-Sitzung, bleibt jedes Programm mit Vulkan beim Start stehen. Fuer Tests `env -u DISPLAY` nehmen.

# Bienenelfe 1.1: zurueck auf Q4_K_M, Seitencache je Experte, Eingaben auf der GPU vom 2026-12-22

Ryzen 7 4800H, GTX 1660 Ti, 30 GB RAM, NVMe an PCIe 3 x4. Profil Performance mit Turbo, 64k Kontext, greedy, KV q8_0. "Bisher" ist `build-main-sm75` mit dem Rezept vom 2026-12-11 (Q3_K_M, 18 GiB RAM-Sperre), "Neu" dieser Stand. Kalt: eigener Server mit leerem Dateicache, 3 Prompts x 160 Tokens. Warm: dieselben Prompts nach einem ersten Prompt.

| Fall, Tokens/s | Bisher, Q3_K_M | Neu, Q3_K_M | Neu, Q4_K_M |
|---|---:|---:|---:|
| Antwort kalt | 25,7 bis 27,6 | 34,5 | 31,3 bis 31,6 |
| Antwort warm | - | 39 bis 45 | 33 bis 39 |
| Antwort nach 10,7k Tokens Eingabe | 24,2 | - | 23,6 |
| Eingabe 4,1k Tokens | 93 bis 100 | 402 | 334 bis 405 |
| Eingabe 10,7k Tokens | 118 | 304 | 295 bis 334 |
| Eingabe 26k Tokens | - | - | 228 bis 241 (108 bis 115 s) |
| Eingabe 56k Tokens | 71 bis 84 (58k, gemessen am 2026-12-11) | - | 171 (330 s) |
| Start bis bereit | 40 bis 52 s | 4 s | 5 s |

Die allererste Antwort nach dem Laden liest noch viel von der SSD (22 bis 28 Tokens/s), dafuer entfallen 35 bis 47 s Wartezeit fuer die RAM-Sperre. Nach langen Eingaben ist die Antwort so schnell wie bisher, nicht schneller.

Q4_K_M ist die bessere Datei: KLD 0,037 (Eigenrauschen des Modells) gegen 0,088, PPL 2,6 % kleiner, deutsche Aufgaben 8/8 gegen 7/8 (gemessen am 2026-12-11). Sie ist mit den neuen Wegen schneller als Q3_K_M vorher. Deshalb steht sie wieder im Rezept.

Die elf Tage alte Q4-Datei liest beim Streaming schlechter als eine frische Kopie: 26,1 statt 31,6 Tokens/s, gleiche Texte.

## Was neu ist

- **`LLAMA_LOAD_THREADS=8`**: Die Gewichte fuer die GPU lesen acht Threads mit `O_DIRECT` am Dateicache vorbei. Bereit nach 4 statt 12 s, und der Cache bleibt fuer die kalten Experten frei. Was schon im Cache liegt, kommt von dort.
- **`LLAMA_BF16_EXACT=1`**: Die Router stehen als F32 in der Datei, enthalten aber nur BF16-Werte. Als BF16 brauchen sie die Haelfte (180 -> 90 MiB), bitgleich. Dasselbe gilt fuer Qwen4, Qwen3.6, Ling 3 flash, Ling tiny und Inkling 2.
- **`GGML_CUDA_TOPK_MOE_LOGIT_BIAS=1`** (+3 % warm): Die Router-Fusion kennt jetzt 384 Experten und den Bias auf den Logits.
- **`GGML_CUDA_FA_KV_MIN=1`** (4k-Eingabe 350 -> 402 Tokens/s): In den Schichten mit gleitendem Fenster rechnet der Attention-Kernel nicht mehr ueber die maskierten Zellen vor dem Fenster. `GGML_CUDA_FA_KV_SCAN_MIN_Q` (1024) ist die Zahl der Abfragen, ab der sich der Blick auf die Maske lohnt.
- **Q3_K-Matvec auf der GPU** (`GGML_CUDA_Q3_K_MMVQ_FAST`, beim Bauen, Standard 1): weniger Ladebefehle, vorzeichenlose Gewichte und ein Teil, den sich die Zeilen eines Blocks teilen. Mit `GGML_CUDA_MMVQ_Q3_K_NCOLS1_ROWS=4` im Mikrobenchmark 59 -> 44 us, bitgleich. Betrifft nur Q3_K-Dateien. Bei Q4_K ist der Kernel mit 250 GB/s schon am Speicherlimit.
- **Aus der Ling- und Inkling-Runde uebernommen**: Seitencache je Experte statt RAM-Sperre, verteiltes Lesen, Pipeline je Experte, Eingaben auf der GPU mit Lesestrecke, verliehener Speicher, mitlaufende heisse Experten, GPU-Fusionen.
- **Aufraeumen fremder Modelldateien** laeuft jetzt neben dem Laden statt davor.
- **BF16-Gewichte rechnen auf Karten ohne Tensor-Kerne in F32**: cuBLAS rundete vorher auch den zweiten Faktor auf BF16. Qwen4 und Inkling 2 enthalten solche Gewichte, ihre Greedy-Texte weichen deshalb teils vom alten Build ab (2 von 3 und 1 von 3 Prompts). Mit der alten Bedingung sind sie gleich, die Geschwindigkeit ist gleich. Ling 3 flash liefert dieselben Texte.

## Vier Fehler, die dabei auffielen

- **Stillstand mit `GGML_SCHED_QUEUE_AHEAD=1`** (einmal in vielen Laeufen): Die GPU wartet auf ein Signal des Hosts, gleichzeitig gab ein Hilfsthread den Lesepuffer frei. `cudaFreeHost` und `cudaFree` warten auf eine ruhende GPU und halten dabei den Treiber fest, also kam das Signal nie. Eine Sperre im CUDA-Backend trennt beides. `test-queue-ahead-free` (neu) steht ohne sie nach 178 Durchlaeufen still, mit ihr laufen 18000 durch. Der Fehler braucht den Knopf und die Lesestrecke zusammen. Die Live-Rezepte nutzten nur eins davon: Qwen4 den Knopf, Ling 3 flash die Lesestrecke.
- **Zurueckgeladener Prompt-Anfang blieb ungenutzt** (`LLAMA_SERVER_APPEND_REUSE`, Standard 1): Eine Slot-Datei enthaelt bei gleitendem Fenster nur das Fenster. Der Server hielt das fuer unvollstaendig und rechnete alles neu, in agollm rund 8 s je neuem Chat. Verlaengert der neue Prompt den Stand nur, bleibt er jetzt erhalten.
- **Absturz bei knappem GPU-Speicher**: Konnte cuBLAS sich nicht mehr einrichten, brach der Server ab. Jetzt gilt das wie ein voller Speicherpool.
- **Voller Pool waehrend einer Eingabe**: Der Server fiel auf 64er-Bloecke zurueck (33 Tokens/s). Jetzt halbiert er den Block (189 Tokens/s statt 241).

Damit das bei Bloecken von 4096 Tokens gar nicht erst vorkommt, bleiben 500 MiB frei (`LLAMA_EXPERT_VRAM_RESERVE_MIB`), und ein eigener Rechenpuffer muss 256 MiB uebrig lassen (`LLAMA_EXPERT_LEND_COMPUTE_KEEP_MIB`). Mit 420 MiB fehlten nach 56k Tokens 40 MiB fuer die Antwort.

## Verworfen

| Variante | Ergebnis |
|---|---|
| Experten der naechsten Schicht vorauslesen (`LLAMA_EXPERT_PAGE_PREFETCH` 8 / 4) | erste Antwort +4 %, danach -2 bis -3 % |
| Umplanen alle 16 Tokens, schnellere Amortisation, anderer Zerfall im Seitencache | im Rauschen |
| Sampling auf der GPU, KV in F16 | kein Gewinn |
| Lesestrecke mit 8 Threads und 768 MiB | gleich schnell |

# Ling 3.0 flash: Seitencache je Experte, verteiltes Lesen, Eingaben auf der GPU vom 2026-12-22

Ryzen 7 4800H, GTX 1660 Ti, 30 GB RAM, NVMe an PCIe 3 x4. Profil Performance mit Turbo, 32k Kontext, greedy, je Lauf ein eigener Server mit kaltem Dateicache. Das Modell (52,7 GiB) ist groesser als der RAM. "Live" ist `workers/llama` (fork `ead782c63`) mit dem bisherigen Rezept, "Neu" dieser Stand mit den Schaltern aus `start-ling-3-flash.sh`.

| Fall, Tokens/s | Live | Live, frische Datei | Neu, frische Datei |
|---|---:|---:|---:|
| Antwort, 3 kurze Prompts x 200 | 11,1 | 12,3 | 19,1 / 19,4 |
| Antwort nach 4,3k Tokens Eingabe | 11,1 | 12,2 | 18,2 / 18,2 |
| Eingabe 216 Tokens | 16,9 | - | 35,8 / 35,7 |
| Eingabe 4,3k Tokens | 31,7 (136 s) | 29,0 | 221,8 / 222,3 (19 s) |
| Eingabe 12,3k Tokens | - | - | 228 (54 s) |
| Eingabe 30,0k Tokens | - | - | 168 (179 s) |

Die Antworten nach 4,3k sind in den Live-Spalten 200 und 100 Tokens lang. Am selben Tag lief der Live-Stand mit der alten Datei auch schon mit 7,9 Tokens/s (go, code, explain, sql x 160). Den Unterschied habe ich nicht untersucht, dazwischen wurde die Datei einmal ganz gelesen.

Eingaben unter 128 Tokens bleiben auf der CPU (13 bis 27 Tokens/s).

## Alte Dateien liest diese SSD langsam

Die fuenf Wochen alte Modelldatei kam mit 190 bis 900 MB/s von der SSD, eine byteweise Kopie mit 3,7 GB/s, auch noch nach drei Stunden. Andere alte Modelldateien liegen bei 200 bis 560 MB/s. Bei Modellen, die staendig von der SSD lesen, lohnt es sich, die Datei neu zu schreiben: mit `dd` kopieren, mit `cmp` vergleichen, umbenennen.

## Woher der Gewinn kommt

- **`GGML_CPU_EXPERT_READ_SPREAD=1`** (+20 bis 26 % Antwort): Vorher stellte ein Thread alle Leseauftraege eines Experten nacheinander, und ein fehlender Experte hielt alle auf. Jetzt teilen sich die Threads die Auftraege in Stuecken von 128 KiB, und die Experten im RAM rechnen zuerst.
- **`LLAMA_EXPERT_PAGES=1`** (+12 %, mit Vorwaermen +16 %): Der Kernel verwirft einzelne Seiten von 4 KiB. Von 20480 Experten lagen 7900 nur teilweise im RAM, das waren 6 bis 7 GB ohne Nutzen. Ein Hilfsthread raeumt jetzt ganze Experten weg, der mit der kleinsten erwarteten Nutzung zuerst. Das ersetzt die RAM-Sperre von 12 GiB. Braucht ein anderes Programm Speicher, gibt er nach.
- **`LLAMA_EXPERT_PAGES_DROP_DIRS`**: Nach dem Wechsel von einem anderen grossen Modell behielt der Kernel dessen Seiten und verwarf die neuen (16 statt 20 Tokens/s). Beim Start verlassen deshalb unbenutzte Modelldateien den Cache.
- **`LLAMA_EXPERT_PAGE_PREFETCH=8`** (+3 bis 4 %): Die Vorhersage der naechsten Schicht verlor frueher, weil die Rechenthreads selbst lasen. Jetzt lesen zwei eigene Threads, und die Auswahl aus den Router-Werten macht der Host.
- **Eingaben auf der GPU** (`GGML_OP_OFFLOAD_MIN_BATCH=64`, `LLAMA_EXPERT_PAGES_STREAM_MIB=256`): Die heissen Experten verleihen ihren Speicher als drei Ladeplaetze, eine Lesestrecke fuellt sie. Experten im Cache kommen von dort, die anderen mit `O_DIRECT` am Cache vorbei. So steht er danach noch fuer die Antwort bereit. Ab 1024 Tokens liest sie alle Experten im Voraus, darunter nur die benutzten (bei 256 Tokens sind das 54 %).
- **`GGML_SCHED_PREFETCH_BIND=1`**: Der Rechenpuffer enthielt eine zweite, unbenutzte Kopie eines Experten-Tensors (420 MiB). Ohne sie passen Bloecke von 3072 Tokens und lange Kontexte. Vorher ging der Speicher nach 10k Tokens aus.
- **Rueckgabe des verliehenen Speichers** in 0,4 statt 18 s: Die Experten kommen parallel und am Cache vorbei zurueck, nicht mehr ueber einzelne Seitenfehler.
- **Schalter aus frueheren Runden**, die hier erst jetzt wirken: Pipeline je Experte (+4,5 %), mitlaufende heisse Experten und verliehener KV-Speicher (S 16 -> 22 bis 27), GPU-Fusionen von Ling tiny (24,9 -> 22,0 ms je Token), `LLAMA_EXPERT_COLD_FIRST` mit `GGML_SCHED_DEFER_HOST_INPUTS` (+2,7 %).

Ein Token braucht jetzt rund 52 ms: etwa 21 ms GPU, 20 ms CPU, der Rest ist vor allem Warten auf die SSD. Die CPU-Experten sind am RAM-Limit (62,8 us je Experte, so schnell wie reines Lesen). Bei Eingaben sind SSD, PCIe und GPU aehnlich stark ausgelastet.

Reicht der GPU-Speicher waehrend einer Eingabe nicht, halbiert der Server den Block und faengt neu an. Vorher lief der ganze Prompt in Stuecken von 8 Tokens.

## Verworfen

| Variante | Ergebnis |
|---|---|
| 12 statt 8 vorhergesagte Experten | 16,9 statt 17,6 Tokens/s, 122 statt 80 MB je Token |
| Heisse Experten oefter tauschen (alle 8 oder 16 Tokens) | 18,2 bis 19,0 statt 18,7, im Rauschen |
| Block mit 4096 Tokens | GPU-Speicher reicht nicht |
| Lesepuffer 512 oder 1024 statt 256 MiB, 8 statt 4 Lesethreads | gleich schnell |
| DSpark-Entwurf mit 3 Tokens | 13,4 statt 13,3 Tokens/s, kostet Kontext (vor dieser Runde gemessen) |
| Sampling auf der GPU | +0,4 %, im Rauschen |
| Schnellerer Q3_K-Kernel | kein Spielraum, der RAM begrenzt |

## Geprueft

- Eingabe mit 472 Tokens auf drei Wegen (Kopie durch den Scheduler, alle Experten gelesen, nur die benutzten): gleicher Text. `LLAMA_EXPERT_LEND_VERIFY=1` findet nach jeder Rueckgabe keine Abweichung.
- 30k Tokens Eingabe mit einem versteckten Kennwort: gefunden. Mehrere Runden mit Tool-Aufruf, Tool-Ergebnis, Chatwechsel und Prompt-Cache in Ordnung.
- 6 GB Fremdbelegung waehrend einer Antwort: 14 Tokens/s, kein Auslagern, danach wieder 20.
- Qwen4, Inkling 2 Mini und Bienenelfe 1.1: gleiche Texte und gleiches Tempo wie in ihren Live-Builds.
- `test-sched-weight-reader` (neu): die drei Wege bitgleich, nicht benutzte Experten sind dabei mit NaN gefuellt.
- Unit-Tests: 63 von 69 bestehen. Die sechs anderen scheitern auch ohne diese Aenderungen (fehlende Modell- und Vokabulardateien, `jinja2`, `test-quantize-fns`). `test-backend-ops`, `test-llama-archs` und `test-quantize-perf` nicht gelaufen.
- Nicht gemessen: die reinen Q4_K_M-Dateien und der DSpark-Entwurf mit den neuen Schaltern.

# Inkling 2 Mini: ganze Schichten im freien KV-Speicher, umgepackte IQ-Gewichte vom 2026-12-22

Ryzen 7 4800H, GTX 1660 Ti, Profil Balanced ohne CPU-Turbo, 56k Kontext, greedy, je Lauf ein eigener Server. "Live" ist `workers/llama-vk` (fork `ead782c63`) mit dem bisherigen Rezept, "Neu" dieser Stand mit den Schaltern unten.

| Fall, Ausgabe in Tokens/s | Live | Neu | Aenderung |
|---|---:|---:|---:|
| 3 kurze Prompts x 250 | 16,74 / 16,77 | 25,82 / 25,71 | +54 % |
| 5k Tokens Eingabe, 300 Ausgabe | 16,05 / 16,29 | 24,84 / 25,02 | +54 % |
| 52k Tokens Eingabe, 211 / 271 Ausgabe | 15,14 | 17,33 | +14 % |
| Caveling 2 Mini, 2 kurze Prompts x 200 | 17,28 | 24,71 | +43 % |
| Swift Inkling 2 Mini, 2 kurze Prompts x 200 | 17,24 | 24,63 | +43 % |
| Profil Performance mit Turbo, 5k Eingabe, 300 Ausgabe | 18,08 | 25,00 | +38 % |

Die letzte Zeile entspricht dem Betrieb in agollm (Caveling 24,1, Swift 23,8). Der Turbo hilft nur dem alten Stand, der neue haengt am RAM. In den kurzen Laeufen von Caveling und Swift steckt die Umwandlung der Gewichte noch mit drin.

Die Eingabe bleibt gleich schnell (5k: 265 gegen 262, 52k: 236 gegen 235 Tokens/s). Der Hoechstwert des Grafikspeichers liegt bei 5617 bis 5647 MiB, vorher 5573 bis 5719.

## Woher der Gewinn kommt

Ein Token besteht aus 48 Schichtdurchlaeufen, die Schichten 6 bis 17 laufen dreimal. Vorher rechnete die CPU 33 davon (etwa 32 ms), jetzt 21 (17 ms). Die GPU braucht 18 ms, das Starten 2 ms.

- **`LLAMA_EXPERT_LEND_KV_LAYERS=14,12,6,16`** (mit `LLAMA_EXPERT_LEND_KV=1`): Der KV-Speicher fuer 56k Kontext belegt 1792 MiB, benutzt wird meist nur der Anfang. Die Experten der genannten Schichten liegen komplett im freien Teil, die erste Schicht in den hoechsten Zellen. Waechst der Kontext hinein, geht die Schicht zurueck auf die CPU, wird er kuerzer, kommt sie wieder (60 bis 70 ms je Schicht). Die Grenzen liegen bei 8k, 20k, 33k und 45k Zellen. Kommt oder geht eine Schicht, wird der Graph neu gebaut (`graph_generation`).
- **`GGML_CPU_MOE_IQ_REPACK=1`**: Die IQ-Formate schlagen je 4 oder 8 Gewichte in einem Gitter nach. Das lastet Zen 2 voll aus, waehrend der RAM wartet. Eine zweite Fassung der Gate/Up-Zeilen speichert jedes Gewicht einzeln (IQ3 4 Bit, IQ2 3 Bit, IQ1 2 Bit). Ein Experte braucht damit 55 bis 73 statt 85 bis 180 us, die CPU liest jetzt mit rund 38 GB/s, also am RAM-Limit. Das Ergebnis ist bitgleich.
- **8 statt 16 Threads**: Mit den umgepackten Gewichten bremst SMT (24,4 gegen 26,2 Tokens/s).
- **Andere feste Schichten** (7, 8, 11, 13, 17 statt 7, 9, 10, 12, 15): Die alten waren die teuersten auf der CPU, das gilt nicht mehr. Die neue Auswahl laesst die kleineren Schichten fuer den KV-Speicher uebrig (+3,7 %).

Die Umwandlung macht ein Hilfsthread, bis dahin rechnet die Standardroutine. In der ersten Fassung wandelten die Rechenthreads selbst um. Nach einem 52k-Prompt war der freie RAM zerstueckelt, der Kernel raeumte fuer jede grosse Speicherseite auf, und der naechste Chat lief nur mit 14,7 bis 21 Tokens/s. Mit dem Helfer sind es im selben Fall 24 bis 26. Die Kopie belegt hoechstens 5,2 GiB RAM (alle 19 nicht festen Schichten umgewandelt).

## Verworfen

| Variante | Ergebnis |
|---|---|
| Sechste feste Schicht im Speicher des Rechenpuffers | +4 % bei kurzem Kontext, Eingaben von 32 bis 511 Tokens scheitern dann an 284 MiB fuer ihren eigenen Puffer |
| Kalte Experten dieser Eingaben auf der CPU | 161 Tokens 5,4 statt 2,8 s |
| Kleine Schichten fest (6, 7, 12, 14, 16) | nur drei Schichten passen in den KV-Speicher, 24,2 Tokens/s |
| `down`-Gewichte in grosse Speicherseiten kopieren | 34,9 statt 36,8 us je Experte, das waeren 0,8 % fuer 2 bis 3 GB RAM |

## Geprueft

- Verliehene Schichten gegen dieselben neun Schichten fest belegt (8k Kontext): 3 x 400 Tokens identisch.
- Kontext waechst in einem Chat auf 35k, schrumpft und kommt aus dem Prompt-Cache zurueck: Kennwoerter aus allen Abschnitten gefunden, auch aus Zellen, die vorher eine Schicht belegte. Kein Unterschied zwischen Kopie und Original (`LLAMA_EXPERT_LEND_VERIFY=1`), Tool-Aufruf und Tool-Ergebnis in Ordnung. 52k Tokens am Stueck ebenso.
- `test-moe-iq-repack` (neu): 2000 Zufallszeilen je Typ und der ganze Ablauf mit 2 und 8 Threads bitgleich zur Standardroutine, auch waehrend der Umwandlung. Er prueft auch, dass die Kopie wirklich benutzt wird.
- Qwen4 nutzt dieselbe Expertenverwaltung: gleiche Texte, 49,6 / 50,0 gegen 48,2 / 48,0 Tokens/s.
- Unit-Tests: sechs von 68 scheitern, dieselben wie im Live-Build `8ca72100f` (fehlende Modell- und Vokabulardateien, `jinja2`, `test-quantize-fns`). `test-backend-ops` nur fuer `MUL_MAT_ID` auf CUDA, `test-llama-archs` und `test-quantize-perf` nicht gelaufen.
- Eingespielt in `workers/llama-vk` und ueber agollm geprueft (alle drei Modelle, je zwei Texte, ein Bild, ein Tool-Aufruf): 22,3 bis 26,5 Tokens/s, neben den uebrigen Diensten bleiben 14,4 GB RAM nutzbar.

# CPU-Experten: Zwei-Token-Kernel und Pipeline vom 2026-12-22

Rechner, Modell und Rezept wie in der Runde vom 2026-12-21 (Profil Balanced, ohne CPU-Turbo, 64k Kontext, je Lauf ein eigener Server). "Live" ist `build-main-sm75` vor dieser Runde, "Neu" dieser Stand mit `LLAMA_EXPERT_CPU_PIPELINE=1`.

| Fall, Ausgabe in Tokens/s | Live | Neu | Aenderung |
|---|---:|---:|---:|
| 6 kurze Prompts x 250, mit Tools, greedy | 45,03 / 46,95 | 48,14 / 47,69 | +4,2 % |
| 3 Code-Edits x 300, mit Tools, greedy | 48,50 / 48,43 | 50,14 / 49,54 | +2,8 % |
| 31,8k Tokens Eingabe, 4 Antworten x 250, greedy | 43,91 | 45,41 | +3,4 % |

Die Texte sind gleich. Ausnahme ist ein Edit-Prompt, der auch im Live-Build von Lauf zu Lauf wechselt. Einzelne Laeufe streuen um bis zu 7 % (31,8k mit nur einer Antwort: Live 38,2 / 34,8, Neu 36,2 / 40,0). In jedem Paar lief Live zuerst, der erste Lauf einer Reihe ist oft langsamer. Das zweite Paar der kurzen Prompts zeigt nur +1,6 %. Belastbar sind 2 bis 3 %.

Dazu passt die Zeit im CPU-Op, die kaum streut: 308 -> 292 us je Schicht durch die Kernel (`LLAMA_EXPERT_TIMING=1`, gleicher Prompt, warmer Dateicache) und 239 -> 229 us durch die Pipeline (eigene Zeitmarken, nur Graphen bis zwei Tokens). Zusammen ist das etwa 1 ms von 38 ms je Schritt.

## Was sich geaendert hat

- **Zwei-Token-Kernel.** Bei der MTP-Pruefung brauchen beide Tokens oft denselben Experten. Fuer Q4_K, Q5_K, Q6_K und IQ4_XS gibt es jetzt je einen AVX2-Kernel, der einen Unterblock einmal auspackt und direkt mit beiden Spalten verrechnet. Vorher liefen Q6_K, IQ4_XS und Q5_K-Gate/Up zweimal einzeln, die Mehrspalten-Kernel lagerten auf den Stack aus. Aus dem L2-Cache sinkt die Zeit fuer Gate und Up eines Experten um 17 bis 33 %. Aus dem RAM sind es im Einzeltest 38,6 -> 30,5 us (IQ4_XS), 40,4 -> 36,5 (Q5_K), 45,4 -> 43,6 (Q6_K) und 31,0 -> 30,7 (Q4_K), also fast so wenig wie fuer ein Token. Die Kernel gelten fuer alle Modelle, ohne Schalter, und liefern dieselben Bits wie vorher.
- **Eingabequantisierung** (`quantize_row_q8_K`) mit AVX2, bitgleich zur Referenz. Die Null-Spalten der GPU-Experten schreiben alle Threads statt nur einem.
- **`LLAMA_EXPERT_CPU_PIPELINE=1`** (Standard 0): Bis 8 Tokens wandert jeder Experte fuer sich von Gate/Up ueber die Aktivierung nach Down, ohne Barrieren dazwischen. Die Down-Zeilen sind in kleinere Teile zerlegt, damit frueh fertige Threads mehr uebernehmen. Ohne diese Zerlegung bringt die Pipeline nichts.

## Grenze

Der CPU-Teil liest jetzt etwa 40 GB/s. Ein reiner Lesetest auf denselben Daten schafft 39 bis 40 GB/s, unabhaengig von Muster, Prefetch-Abstand und Threadzahl. Schnellere Kernel helfen hier nicht mehr, nur weniger gelesene Bytes.

## Verworfen

| Variante | Ergebnis |
|---|---|
| Experten der naechsten Schicht vorab in den L2/L3 laden (Router der naechsten Schicht, 8 Hilfsthreads) | 38 bis 43 % der kalten Experten getroffen, aber die GPU-Phase wird 30 bis 40 us je Schicht laenger und der CPU-Teil nicht kuerzer; mit und ohne Helfer auf dem Kern des Hauptthreads |
| Pipeline mit fester Zeilenaufteilung | 243 bis 248 statt 240 us |
| 12 / 16 Threads | 233 / 238 statt 228 us, GPU-Phase nicht kuerzer |
| Prefetch 1 bis 8 KiB voraus, Gate und Up nacheinander | 37 bis 39 statt 39 GB/s |

`__builtin_prefetch` in dichten Folgen wirkt auf Zen 2 nicht: Die meisten Anforderungen fallen weg, erst echte Ladebefehle fuellten den Cache.

## Geprueft

- `test-moe-multi-row` vergleicht die Pipeline mit 2, 4 und 8 Threads bitweise gegen einen Thread, die Kernel gegen ein Skalarprodukt der dequantisierten Werte und die Eingabequantisierung gegen die Referenz. Zwoelf Testprozesse gleichzeitig: kein Fehler.
- Sieben von 70 Tests scheitern, dieselben wie im Live-Build (fehlende Vokabulardateien, fehlendes `jinja2`, `test-quantize-fns` und `test-quantize-perf` stuerzen bei einem Typ ohne CPU-Kernel ab). Lang laufende Tests (`test-backend-ops` komplett, `test-llama-archs`) liefen nicht mit, nur `MOE_COLD` und `MUL_MAT_ID`.
- MiniCPM5-15B, Flint, Nemotron-Bolt, LingLoop und Bienenelfe liefern auf dem neuen Build dieselben Texte. Ihre Geschwindigkeit streute zu stark fuer eine Aussage, langsamer war keines.

# Qwen4, Experten im freien KV-Speicher vom 2026-12-21

Rechner, Modell und Rezept wie in der Runde vom 2026-12-18 (Profil Balanced, ohne CPU-Turbo, 64k Kontext, je Lauf ein eigener Server). Gemessen wurde ueber den Chat-Endpunkt mit Tool-Definitionen, weil 83 von 92 protokollierten Qwen4-Anfragen eine Tool-Grammatik mitbringen. "Live" ist `build-main-sm75` mit dem Rezept, "Neu" dieser Stand mit allen Schaltern unten. Eingespielt am 2026-12-22, `tokens_per_second` im Rezept 36 -> 45.

| Fall, Ausgabe in Tokens/s | Live | Neu | Aenderung |
|---|---:|---:|---:|
| 3 kurze Prompts x 500, Temperatur 1,0 | 35,92 / 36,48 / 34,80 | 44,51 / 45,73 | +26 % |
| 2 Prompts x 1000, Temperatur 1,0 | 36,19 | 47,69 | +32 % |
| 5 lange Prompts (1,9k bis 4,4k Tokens) x 384, greedy | 38,53 | 44,13 | +15 % |
| 31,8k Tokens Eingabe, 384 Ausgabe, greedy | 35,03 | 40,27 | +15 % |
| 3 Code-Edits x 700, ohne Denken, greedy | 49,43 | 75,60 | +53 % |

Eingabe: 377 gegen 380 Tokens/s bei den fuenf langen Prompts, 358 gegen 357 bei 31,8k. Die Texte beider Staende unterscheiden sich, weil andere Experten auf der GPU liegen (CPU und GPU runden verschieden) und der Entwurf anders gezogen wird. Gleiche Laeufe desselben Stands liefern gleiche Texte, ihre Geschwindigkeit streut um bis zu 5 %. Der erste Lauf nach einem Build ist langsamer und zaehlt nicht. Ausser der ersten Zeile stammen alle Werte aus je einem Lauf.

## Hot-Experten im freien Teil des KV-Speichers

Der KV-Speicher fuer 64k Kontext belegt 1600 MiB, meist sind davon nur 8k bis 16k Zellen in Gebrauch. Mit `LLAMA_EXPERT_LEND_KV=1` besteht er aus Bloecken von 2 MiB, die zusaetzlich im Adressbereich der Experten-Speicher liegen (CUDA-VMM, ein Block mit zwei Adressen). Die Zuordnung ist fest, erfasste CUDA-Graphen bleiben gueltig. Bei kurzem Kontext haelt jede Schicht 32 bis 34 statt 16 Experten auf der GPU. Waechst der Kontext, gibt der Experten-Cache die Bloecke zurueck und nullt sie, die betroffenen Experten rechnet wieder die CPU. Spaeter frei werdende Bloecke fuellt die laufende Umplanung (`_FILL`, 4 je Schicht). Nie verliehen werden die ersten `_MIN_CELLS` (4096) Zellen und `_MARGIN` (1024) Zellen Vorlauf.

Gewinn auf einem Prompt: 42,2 -> 36,5 ms je Schritt.

Die erste Fassung hatte hier einen schweren Fehler: Die Umplanung hob die Grenze auf "benutzte Zellen + 1024" an, ohne die Bloecke darunter zurueckzuholen. Wuchs der Kontext danach um weniger als 1024 Zellen, schrieben KV-Cache und Experten in denselben Speicher. Folge waren NaN-Logits ("!!!!" oder HTTP 500) beim zweiten von zwei aehnlich langen Prompts. Gefunden hat ihn erst eine Kette aus Prompt, 80 Ausgabe-Tokens und einem etwas laengeren zweiten Prompt, alle Tempomessungen liefen unauffaellig durch. Jetzt darf die Umplanung die Grenze nur senken, `kv_use` bricht ab, wenn der Experten-Cache noch benutzte Zellen haelt, und `LLAMA_EXPERT_LEND_VERIFY=1` vergleicht bei jeder Umplanung alle Experten-Speicher mit dem Original statt nur die zurueckgegebenen Bereiche.

## Umplanung neben dem Decode

Ein Replay aufgezeichneter Routing-Folgen zeigte: Eine feste Schwelle tauscht bei langen Antworten zu wenig. `LLAMA_EXPERT_DECODE_REPLAN_PAYBACK=2.5` verlangt einen Vorsprung von 2,5 / bisherige Tokens, `_KEEP=0.9` gewichtet aeltere Zugriffe schwaecher. Die Trefferquote stieg bei 1000 Tokens von 49,7 auf 66,8 % und von 42,2 auf 56,5 %.

Die zusaetzlichen Tausche kosteten blockierend etwa 0,9 ms je Schritt und zehrten den Gewinn auf (deshalb schienen kleinere Schwellen am 2026-12-18 nutzlos). `LLAMA_EXPERT_DECODE_REPLAN_ASYNC=2` markiert die verdraengten Experten sofort als kalt, kopiert die neuen in einem eigenen Thread und nutzt sie ab dem zweiten Graphen danach. Die feste Zahl haelt die Ausgabe reproduzierbar. Ergebnis bei 1000 Tokens: 42,3 -> 37,9 ms je Schritt. Bei 300 Tokens mit wechselndem Thema gibt es keinen Unterschied.

## Kopier-Entwuerfe auf der GPU

`LLAMA_EXPERT_TMAX=33` laesst auch die Pruefung langer ngram-Entwuerfe die GPU-Experten nutzen, der Entwurf darf 32 statt 16 Tokens lang sein. Mit 8 Experten je Schicht war das frueher langsamer. Damit der MTP-Nachlauf zwischen zwei Eingabebloecken nicht jedes Mal die verliehenen Speicher zurueckholt (Eingabe -8 %), bleibt der Verleih mit `LLAMA_EXPERT_LEND_MTP_KEEP=1` bestehen, solange ein MTP-Graph keinen Experten-Speicher liest. Das Zurueckschreiben faellt dadurch in den ersten Ausgabeschritt: Ein Tool-Aufruf mit 28 Tokens zeigt 35,7 statt 41,5 Tokens/s, die Zeit fehlt dafuer bei der Eingabe.

## Sampling und Scheduler

- `LLAMA_BACKEND_SAMPLING_GRAMMAR=1`: Das GPU-Sampling bleibt bei einer Grammatik aktiv, der Host prueft nur das gezogene Token und zieht nach einer Ablehnung aus den vollen Logits neu. 46,3 -> 43,5 ms je Schritt, gleiche Ausgaben. Die erste Fassung stuerzte bei einer Ablehnung ab, weil die Sampler-Kette ihre GPU-Glieder auf dem Host ueberspringt.
- `LLAMA_SPEC_COUPLED=1`: Entwuerfe werden aus der MTP-Verteilung gezogen und nach der Regel des spekulativen Samplings angenommen. Ein Test mit 60 Verteilungen und je 1,2 Millionen Ziehungen (vier Startwerte) fand keine Abweichung von der Zielverteilung.
- `GGML_SCHED_VIEW_UID`, `GGML_SCHED_QUEUE_AHEAD`, `GGML_SCHED_ASYNC_USER_INPUTS=16384`, `LLAMA_BATCH_SEQ_CPL_FAST`, `LLAMA_REASONING_EOG_MASK_FAST`: zusammen 42,2 -> 39,9 ms je Schritt, gleiche Ausgaben.
- `GGML_CUDA_HC_FUSION`, `GGML_CUDA_NORM_Q8_1_ROWS=8`, `GGML_CUDA_MOE_COMBINE_ADD`: kleine Kernel um die Hyper-Connections und die Expertensumme zusammengefasst, 36,4 -> 35,9 ms je Schritt, gleiche Ausgaben. `test-backend-ops` hat dafuer zwei neue Testgruppen.

Zwei aeltere Fehler sind ohne Schalter behoben: Der Speicher des MTP-Eingangs `h_nextn` konnte wiederverwendet werden, wenn der Ausgang nur eine Ansicht eines anderen Tensors ist. Und ein auf der GPU gezogenes Ende-Token in einem offenen Denkblock fuehrte auf dem Host zu einem Zugriff vor den Anfang der Kandidatenliste (derselbe Pfad wie bei der abgelehnten Grammatik).

## Verworfen

| Variante | Ergebnis |
|---|---|
| Zwei MTP-Entwuerfe je Schritt | 38,3 statt 43,2 Tokens/s, mit Mindestwahrscheinlichkeit 0,6 39,3 |
| Plaetze nach Nutzen auf die Schichten verteilt | Trefferquote 40,9 statt 40,6 % (berechnet) |
| `GGML_CUDA_MMVQ_EPI_CONV`, `GGML_CUDA_CPY_2D_MIN_ROW_BYTES=64` | 40,4 statt 39,9 ms je Schritt |
| Kopier-Entwuerfe mit 48 Tokens | 66,9 statt 65,2 Tokens/s, Annahme sinkt |

Je Schritt rechnet die GPU jetzt etwa 24 ms und wartet 12 ms auf die CPU. Die grossen Matrixkerne laufen mit 224 bis 265 GB/s am Speicherlimit. Offen sind die Hyper-Connection-Kerne mit rund 170 GB/s (hoechstens 0,6 ms je Schritt).

## Geprueft

- Speicherkontrolle mit `LLAMA_EXPERT_LEND_VERIFY=1` in zwei Ketten mit 21 Anfragen (Wachsen, Abbruch, neuer Chat, Rueckkehr aus dem Prompt-Cache, Tool, Edits bei 4,5k bis 9k Kontext): 191 Pruefungen, 0 Abweichungen. Kennwort in allen Faellen richtig, auch in der Kette mit 32k.
- Tool-Testreihe (18 mehrstufige Aufgaben): 18 von 18 mit beiden Staenden.
- Strikte JSON-Schemas bei Temperatur 0 bis 1,8: alle Antworten gueltig.
- Verteilung des Samplers im laufenden Server (2600 gezogene Tokens): z-Werte zwischen -0,7 und 1,4, kein Token ausserhalb der Kandidaten.
- Die zehn anderen Rezepte auf diesem Build liefern bitgleiche Texte wie der Live-Build.
- Sieben von 62 CPU-Tests scheitern, alle auch im Live-Build. `TOP_K_MASK` in `test-backend-ops` pruefte uninitialisierte Waechter-Tensoren und scheiterte je nach Speicherinhalt, der Testfall fuellt sie jetzt.

VRAM-Spitze im Haertetest: 5670 von 5748 MiB (Live in der einfacheren Kette: 5618).

# Qwen4, GPU-Speicher fuer 16 Experten je Schicht vom 2026-12-18

Auf dem Ryzen 7 4800H und der GTX 1660 Ti (5748 MiB nutzbar) lief Qwen4-35B-A3B UD-Q4_K_M mit dem agollm-Rezept bei 64k Kontext im Profil Balanced ohne CPU-Turbo. Jeder Lauf startete einen eigenen Server, waermte mit einem kurzen Prompt auf und erzeugte mit Greedy-Sampling die angegebene Zahl an Tokens. "Live" ist `build-main-sm75` mit dem Rezept, "Neu" der Build dieser Runde mit `LLAMA_EXPERT_LEND_COMPUTE=1` und `LLAMA_EXPERT_VRAM_RESERVE_MIB=525`. Die Aenderungen sind nicht committet und nicht in agollm eingespielt.

| Fall | Live | Neu | Aenderung |
|---|---:|---:|---:|
| 3 kurze Prompts x 384 Tokens, Ausgabe | 37,54 / 37,53 / 37,59 | 40,92 / 39,87 | +7,6 % |
| 5 lange Prompts (1,9k bis 4,4k Tokens) x 384, Ausgabe | 35,05 / 36,12 | 37,35 / 37,54 | +5,2 % |
| Dieselben 5 Prompts, Eingabe (14491 Tokens) | 40,20 / 39,32 s | 38,20 / 38,72 s | -3,3 % Zeit |
| 31825 Tokens Eingabe, 384 Ausgabe | 32,57 / 36,16 | 35,96 / 36,91 | +6 % |
| Dieselbe Eingabe, Tokens/s | 365,0 / 366,8 | 355,0 / 360,5 / 363,9 / 361,4 | -1,5 % |
| Edit (772 Tokens Eingabe), 2 Anfragen x 600 | 37,07 / 35,87 | 43,69 / 50,38 | +29 % |

Die Werte sind Tokens/s je Lauf, bei mehreren Prompts das Mittel. Der 30k-Fall hat nur zwei Paare mit unterschiedlichen Ausgaben, die Differenz bei der Eingabe liegt in der Groessenordnung der Streuung. Beim Edit-Fall brach der Live-Stand in einem frueheren Lauf bei der zweiten Anfrage mit HTTP 500 ab (siehe unten).

## Rechenpuffer leiht sich Speicher der Experten

Beim Anlegen des Kontexts reserviert der Scheduler einen Rechenpuffer fuer den groessten Graphen (656,99 MiB). Dieser Speicher fehlte bisher den festen Experten. Mit `LLAMA_EXPERT_LEND_COMPUTE=1` gibt der Kontext den Puffer vor dem Aufbau des Experten-Caches frei. Graphen mit mehr als `LLAMA_EXPERT_TMAX` Tokens lesen die GPU-Experten nicht. Ihr Rechenpuffer belegt deshalb den Speicher der Experten, wenn sonst weniger als Puffergroesse plus `LLAMA_EXPERT_LEND_COMPUTE_KEEP_MIB` (Standard 64) frei waeren. Vor dem naechsten kleinen Graphen schreibt der Server die Experten zurueck (98 ms fuer 588 MiB, dazu 39 ms je Prefetch-Platz). Voraussetzung ist `LLAMA_EXPERT_LEND_PARTIAL=1`.

Der Graph-Allokator bekam dafuer einen Verleiher (`ggml_gallocr_set_borrow`, `ggml_backend_sched_set_compute_provider`) und das CUDA-Backend einen Puffer-Alias auf fremden Speicher (`ggml_backend_cuda_buffer_alias`). Die automatische Platzwahl kommt mit 525 MiB Reserve auf 16 statt 8 Experten je Schicht (1,25 GiB). 17 Plaetze waren nicht messbar schneller (40,92 gegen 40,19 und 40,93 Tokens/s) und lassen 75 MiB weniger frei. Die drei Prefetch-Plaetze fuer die Eingabe passen weiterhin.

Mit gleichem S lieferten eigener und geliehener Puffer dieselben Ausgaben. Eine Folge aus zehn Anfragen (4k- und 9k-Prompt, Folgefrage mit Prompt-Cache, Edit, Tool-Aufruf, Sampling) lief mit erzwungenem Verleih und `LLAMA_EXPERT_LEND_VERIFY=1` ohne Fehler: 264 Pruefungen, nach dem Zurueckschreiben keine Abweichung. Die VRAM-Spitze lag bei 5588 MiB, beim 30k-Prompt bei 5580 MiB.

## Sampler-Wechsel ohne neue Reservierung

Der Server entfernt den Backend-Sampler beim Freigeben eines Slots, setzt ihn pro Anfrage und stellt ihn nach jedem nur teilweise angenommenen Entwurf wieder her. Jeder dieser Aufrufe erzwang bisher `sched_reserve`: 335 ms, voruebergehend 657 MiB fuer den groessten Graphen und verwaiste CUDA-Graphen, die erst nach 10 s verschwanden. Bei zwei Edit-Anfragen hintereinander endete das im Live-Stand mit `cudaMalloc failed: out of memory` und HTTP 500. Der Fehler trat in einem von zwei Vergleichslaeufen auf.

`llama_set_sampler` verwirft jetzt nur die gecachten Graphen (`LLAMA_SAMPLER_CHANGE_RESERVE=0`, 1 = altes Verhalten). `LLAMA_BACKEND_GRAPH_EVICT=1` gibt bei einer echten Reservierung die CUDA-Graphen sofort frei und wiederholt eine gescheiterte Graph-Allokation einmal ohne sie. Fuenf Edit-Anfragen in Folge liefen ohne Fehler. Beide Schalter wirken in jedem CUDA-Rezept mit Backend-Sampling.

## Top-k mit fester Reihenfolge

Der Radix-Kernel fuer lange Zeilen (QSA-Gather) trug die Indizes ueber atomare Zaehler ein. Reihenfolge und Auswahl bei gleichen Werten wechselten von Lauf zu Lauf, die nachfolgende Summe damit auch. Bei 4k Tokens unterschieden sich die Log-Wahrscheinlichkeiten des ersten Tokens zwischen gleichen Durchgaengen um bis zu 1,0. Im Live-Stand stimmte bei den fuenf langen Prompts nur einer von fuenf Ausgabe-Hashes zwischen zwei Laeufen ueberein.

`GGML_CUDA_TOPK_RADIX_ORDERED=1` (Standard) ordnet jedem Thread feste Spalten zu, zaehlt im letzten Histogramm-Durchlauf mit und bestimmt die Schreibpositionen ueber eine Praefixsumme. Der Kernel braucht keinen zusaetzlichen Durchlauf (30k Eingabe: 363,9 und 361,4 gegen 362,1 Tokens/s mit dem alten Verhalten). Drei gleiche Durchgaenge liefern jetzt identische Log-Wahrscheinlichkeiten, die Hashes der kurzen und der langen Prompts stimmen zwischen den Laeufen ueberein (3/3 und 5/5). `test-backend-ops` bestand auf CUDA 14331 von 14331 Tests, davon 455 fuer Top-k.

## Verworfen

`LLAMA_EXPERT_PROMPT_REPLAN_TRACE=1` meldet jetzt zusaetzlich den Anteil der Zugriffe, den die jeweils aktuelle Auswahl bediente (`served`). Bisher stand dort nur die Auswahl am Ende der Anfrage.

| Variante | GPU-Treffer | Tokens/s | Urteil |
|---|---:|---:|---|
| Nur laufender Austausch (Rezept), 5 lange Prompts | 31,3 % | 37,23 | bleibt |
| Auswahl aus dem Prompt, dann fest | 28,0 % | 37,34 | entfernt |
| Auswahl aus dem Prompt, dann Austausch mit Startgewicht 256 Tokens | 29,3 % | 37,80 | entfernt |
| Wechselschwellen 0,02 / 0,015, 3 kurze Prompts | 41,4 statt 36,5 % | 40,00 / 39,85 statt 40,26 / 40,32 | nicht uebernommen |

Die Auswahl aus dem Prompt sah auf einem frischen Server mit einem einzelnen 4k-Prompt gut aus (34,2 statt 28,5 % Treffer, 37,5 statt 36,1 Tokens/s). Auf dem gemischten Satz verliert sie: Die Auswahl der vorherigen Anfrage ist meist schon passend, und das Lesen eines Prompts sagt die Experten der Antwort schlecht voraus (Python-Prompt 20,6 statt 30,2 %). Die Zaehlung kostete ausserdem 2 bis 5 % bei der Eingabe. Kleinere Schwellen verdoppeln die Wechsel (1761 statt 893 je Lauf, 3279 statt 1664 MiB Kopien zur GPU) und zehren den Gewinn auf. Profilgewicht 0,4, Intervall 16 und zehn Wechsel je Schicht brachten ebenfalls nichts.

Ohne Wirkung blieben auch eine laengere Aufwaermphase fuer CUDA-Graphen (2, 4 oder 8 Aufrufe) und eine Gewichtung der Prompt-Zaehlung auf das Ende. Nicht gebaut wurden die Uebertragung nur der gewichteten Summe der CPU-Experten (etwa 1,5 %) und eine mit dem Gather verschmolzene Attention (etwa 2 % bei langem Kontext).

## Eingespielt am 2026-12-19

`build-main-sm75` ist aus diesem Stand gebaut. Im agollm-Rezept stehen `LLAMA_EXPERT_LEND_COMPUTE=1`, `LLAMA_EXPERT_LEND_COMPUTE_KEEP_MIB=64`, `LLAMA_EXPERT_VRAM_RESERVE_MIB=525`, `LLAMA_SAMPLER_CHANGE_RESERVE=0`, `LLAMA_BACKEND_GRAPH_EVICT=1` und `GGML_CUDA_TOPK_RADIX_ORDERED=1`.

| Qwen4 auf dem Live-Build mit dem Rezept | Ausgabe Tokens/s | Eingabe |
|---|---:|---:|
| 3 kurze Prompts x 384 | 39,59 | |
| Edit, 2 Anfragen x 600 | 43,39 / 49,21 | 225 / 237 Tokens/s |
| 5 lange Prompts x 384 | 37,08 | 39,14 s fuer 14491 Tokens |
| 31,8k-Prompt x 384 | 35,52 | 357 Tokens/s |

Alle zehn Ausgaben stimmen mit der Abschlussmessung vom Vortag ueberein. Die VRAM-Spitze lag bei 5622 MiB, einen Speicherfehler gab es nicht.

Vier weitere Rezepte des Live-Builds liefen mit je 200 Tokens auf dem alten und dem neuen Build. Qwen3.5-4B-3D-Coder mit wechselndem Sampler: 64,97 und 64,90 Tokens/s, sechs gleiche Ausgaben. MiniCPM5-15B: 45,80 und 45,06 Tokens/s im Mittel ueber je drei Laeufe, gleiche Ausgaben; Laeufe desselben Builds streuen dort um 4 %. Flint: gleiche Ausgaben. Nanbeige4.3-3B mit wechselndem Sampler: 55,79 und 56,08 Tokens/s ueber je zwei Laeufe. Mit Sampling weichen bei Nanbeige auf beiden Builds einzelne Ausgaben von Lauf zu Lauf ab.

Skripte, Prompts und Ergebnisse liegen lokal unter `benchmark-results/qwen4-lend-20261218/`. `q4.sh` startet einen Lauf, `stress.py` die Anfragefolge, `det.py` den Vergleich gleicher Durchgaenge, `final.log` enthaelt die Abschlussmessung, `deploy/` die Pruefungen vom 2026-12-19.

# Qwen4 in agollm am 2026-12-13

Das Rezept `config/llama/qwen4-35b-a3b.yaml` in agollm verwendet jetzt die Kombination aus dem folgenden Vergleich. `GGML_OP_OFFLOAD_MIN_BATCH=128` verschiebt die Schwelle fuer den GPU-Offload. Die GPU startet mit acht Experten pro Schicht aus dem Chat-Profil. Der Server zaehlt die Auswahl der Experten bei kleinen Graphen mit bis zu zwei Tokens. Er prueft erstmals nach mindestens 16 und danach alle 32 ausgewerteten Tokens des Hauptmodells, ob ein Wechsel lohnt. Die Zaehler laufen innerhalb einer Anfrage weiter und beginnen bei jeder neuen Anfrage bei null.

Bis zu sechs Plaetze pro Schicht koennen bei einer Pruefung wechseln. Der Wert eines Experten ist sein Anteil an den Zugriffen plus 0,8 mal sein Anteil am Startprofil. Fuer einen Wechsel braucht der Kandidat mindestens zwei Zugriffe und anfangs mehr als 0,0425 Vorsprung, spaeter mehr als 0,02975. Das gilt bei positivem `LLAMA_EXPERT_DECODE_REPLAN_INTERVAL` im festen Experten-Cache. Ohne diesen Schalter bleibt die bisherige Platzierung nach der Eingabe verfuegbar. Das Rezept nutzt die regulaere libllama aus `build-main-sm75/bin`.

Der Router fordert beim Modellwechsel zunaechst sein normales Leistungsprofil an. Der Qwen4-Server schaltet vor dem Laden der Gewichte und fuer die Inferenz auf Balanced ohne CPU-Turbo. Nach zwei Sekunden Leerlauf stellt `scripts/qwen4-power.sh` den vorherigen Turbozustand wieder her. Sobald kein anderer Worker mehr arbeitet, gilt wieder das Batterieprofil. Der Turbo-Schalter wirkt systemweit. Der Dienstbenutzer braucht auf diesem Rechner die bereits vorhandene Berechtigung fuer `sudo -n /usr/bin/tee /sys/devices/system/cpu/cpufreq/boost`.

Beim Test ueber die agollm-Chat-API wechselte der Rechner nach 0,81 s auf Balanced ohne Turbo. Die Antwort kam nach 24,16 s inklusive Modellwechsel. Ein separater Dienststopp innerhalb der zwei Sekunden Nachlaufzeit stellte ebenfalls Batterieprofil und Turbo wieder her. Der Server ignoriert ein zweites SIGTERM beim Herunterfahren, damit die Freigabe trotz der Signale von systemd und Router zu Ende laeuft. Zweimal Ctrl+C beendet ihn weiterhin direkt.

Die Kontrolle verwendete den von agollm gestarteten Worker direkt auf Port 18080 mit derselben Aufwaermphase und denselben zwoelf Aufgaben wie der Vergleich. Lauf 1 pruefte die Inferenz, Lauf 2 zusaetzlich die Umschaltung beim Laden und den korrigierten Server. Der Mittelwert der Ausgaberaten betrug 37,81 Tokens/s, die Gesamtzeit fuer Ein- und Ausgabe 136,22 s. Die Werte enthalten weder Modellstart noch Aufwaermen. Es gab in dieser Kontrolle keinen erneuten Vergleich mit dem Ausgangsstand.

| Lauf mit je 12 x 384 Tokens | Tokens/s | Gesamt | Tctl max. waehrend der Inferenz | Gleiche Ausgabe-Hashes wie im Siegerlauf |
|---|---:|---:|---:|---:|
| `live-142411` | 38,23 | 134,81 s | 73,75 C | 12/12 |
| `live-143024` | 37,39 | 137,63 s | 73,50 C | 12/12 |

Beide Laeufe bestaetigten die 2022 von 2598 angenommenen MTP-Vorschlaege. Die 151 Aktualisierungen mit insgesamt 2868 Wechseln einschliesslich Aufwaermen stimmten jeweils nach Fensterlaenge, Anzahl der Wechsel, Zahl der betroffenen Schichten und protokollierter Datenmenge mit `stock-combo-nb-balanced` ueberein. Die Messdaten, `verify-winner.py` und `verify-switch.py` liegen lokal unter `benchmark-results/qwen4-predict-20261213/`. Der WLAN-Linkzaehler blieb bei 2.

# Qwen4 nach dem Zuruecksetzen der GPU-Takte am 2026-12-13

Auf dem Ryzen 7 4800H und der GTX 1660 Ti liefen alle folgenden Versuche ohne GPU-Uebertaktung. Die Vega war auf 1600 MHz eingestellt. NVML meldete durchgehend 0 MHz Offset fuer GPU-Kern und Grafikspeicher. Ein separater Durchgang waermte den Dateicache auf. Pro Variante startete ein eigener Server mit 64k Kontext, acht CPU-Threads und acht GPU-Plaetzen pro Schicht. Nach einem Aufwaermprompt erzeugte Qwen4-35B-A3B UD-Q4_K_M je 384 Tokens fuer die zwoelf Aufgaben aus `mix12.jsonl`. Die Ausgaberate ist das arithmetische Mittel der zwoelf Raten. Die Zeiten sind die Summen der Servermessungen ohne Laden und Aufwaermen. Der CPU-Sensor Tctl wurde etwa einmal pro Sekunde ab dem Serverstart ausgelesen.

| Balanced ohne CPU-Turbo, 12 x 384 Tokens | Laeufe | Tokens/s | Eingabe | Ausgabe | Gesamt | Tctl max. |
|---|---:|---:|---:|---:|---:|---:|
| Ausgangsstand `e2161a870` und damaliges Rezept | 2 | 31,14 | 20,85 s | 148,69 s | 169,55 s | 72,8 C |
| Aktiver Build und agollm-Rezept | 2 | 37,05 | 25,26 s | 124,50 s | 149,77 s | 71,9 C |
| Aktives Rezept mit adaptiver Platzierung | 1 | 35,69 | 25,87 s | 129,34 s | 155,21 s | 71,5 C |
| Aktives Rezept mit Offload ab 128 | 1 | 34,55 | 14,61 s | 133,61 s | 148,22 s | 76,3 C |
| Adaptive Platzierung und Offload ab 128 | 2 | 37,30 | 14,42 s | 123,94 s | 138,35 s | 76,5 C |

Der Vergleich mit dem archivierten Ausgangsstand verwendet dieselben Startparameter und Umgebungswerte wie `ref1` vom 12.12. Die Ausgaberaten betrugen 30,21 und 32,06 Tokens/s gegenueber 37,10 und 37,00 mit dem aktiven Rezept. Die Reihenfolge der beiden Builds war im zweiten Vergleich umgekehrt. Bei allen vier Laeufen stimmten die zwoelf Ausgabe-Hashes und die je Aufgabe angenommenen Vorschlaege ueberein (2017 von 2602 insgesamt). Das aktive Rezept war im Mittel bei jeder Aufgabe schneller. Es brachte +18,99 % bei der Ausgabe und sparte 19,78 s fuer Ein- und Ausgabe zusammen. Die 20-Prozent-Marke liegt fuer diese Messreihe bei 37,36 Tokens/s.

Die Kombination aus adaptiver Platzierung und `GGML_OP_OFFLOAD_MIN_BATCH=128` erreichte 38,06 und 36,54 Tokens/s. Das Mittel liegt 19,80 % ueber dem Ausgangsstand. Gegenueber dem aktiven Rezept ist der Unterschied von +0,68 % kleiner als die Schwankung zwischen den beiden Laeufen. Von 11,41 s Zeitgewinn stammten 10,85 s aus der Verarbeitung der kurzen Eingaben (51 bis 84 Tokens). Die Kombination lieferte in beiden Laeufen untereinander gleiche Hashes und nahm 2022 von 2598 Vorschlaegen an. Alle zwoelf Hashes wichen vom aktiven Rezept ab. Die Messung erlaubt keine Aussage ueber die Antwortqualitaet. Das agollm-Rezept blieb unveraendert.

Mit dem System76-Profil Performance und aktivem CPU-Turbo erreichte das aktive Rezept 36,61 Tokens/s bei maximal 100,9 C. Die adaptive Expertenauswahl aus dem folgenden Abschnitt erreichte 36,40 Tokens/s bei maximal 102,3 C. Die 160 Aktualisierungen uebertrugen 4996 MiB in insgesamt 1,14 s. Beim Versuch mit adaptiver Auswahl und `GGML_OP_OFFLOAD_MIN_BATCH=128` brach der Test bei einem Messwert von 103,75 C ab. Bei 103 C war im Messskript eine vorsorgliche Abbruchgrenze gesetzt. Der unvollstaendige Lauf geht in keinen Vergleich ein.

Zur Trennung von CPU-Turbo und Energieprofil lief das aktive Rezept einmal mit Performance ohne Turbo. Dabei sank die Spitze auf 72,3 C und die Ausgabe auf 35,18 Tokens/s. Die Eingabe und Ausgabe dauerten zusammen 157,01 s. Balanced ohne Turbo erreichte mit unveraenderten Ausgabe-Hashes und derselben Zahl an generierten und angenommenen MTP-Vorschlaegen 149,77 s und maximal 71,9 C. Das ist bei der Gesamtzeit praktisch gleichauf mit Performance und Turbo (149,91 s). Fuer die beiden Performance-Einstellungen gab es jeweils einen vollstaendigen Durchgang mit dem aktiven Rezept.

Der separate Test mit 4070 Eingabetokens und 256 Ausgabetokens lief im Profil Balanced mit CPU-Turbo. Das aktive Rezept brauchte 15,70 s (35,26 Tokens/s bei der Ausgabe), die adaptive Auswahl 15,52 s (35,63) und die Kombination mit der hoeheren Auslagerungsschwelle 15,75 s (34,55). Alle drei Ausgaben unterschieden sich. Ein einzelner Prompt reicht nicht fuer eine allgemeine Aussage zu langen Kontexten.

Unter `benchmark-results/qwen4-predict-20261213/` liegen der lokale Testablauf in `stock.py`, die Auswertung in `stock_report.py`, `stock_pairs.py` und `stock_stats.py` sowie der Temperaturverlauf in `qwen4-taktvergleich.png`. Der durch ein Terminationssignal unvollstaendige zweite Lauf des Ausgangsstands wurde wiederholt. Die Auswertung nutzt nur vollstaendige Durchgaenge. Es gab in dieser Serie keinen Neustart und keinen Wechsel des WLAN-Linkzaehlers. CPU-Turbo und Energieprofil wurden nach den Tests zurueckgesetzt, beide GPU-Uebertaktungen blieben aus.

# Qwen4, Expertenauswahl waehrend der Antwort vom 2026-12-13

Der zweite Versuch nutzt die Zugriffe auf jede Schicht seit Beginn der aktuellen Antwort. Er prueft erstmals nach 16 verarbeiteten Tokens des Hauptmodells, dann alle 32 Tokens, ob sich ein Wechsel lohnt. Nur Batches mit einem oder zwei Tokens zaehlen. Fuer jeden Experten wird sein Anteil an den Zugriffen zum 0,8-fachen Anteil im Chat-Profil addiert. Ein Kandidat muss mindestens zweimal vorgekommen sein und den schwaechsten belegten Platz um mehr als 0,34/8 uebertreffen, spaeter um mehr als 0,238/8. Pro Schicht wechseln hoechstens sechs Plaetze. Die Gewichte bleiben ueber Anfragen hinweg auf der GPU, die Haeufigkeitszaehler beginnen pro Anfrage bei null.

Zur Vorauswahl dienten 413 aufgezeichnete Pruefschritte und 1440 Kombinationen aus Intervall, Gewichtung, Wechselgrenze und weiteren Parametern. Die Simulation schaetzt die Zeit fuer unterschiedliche CPU-Gewichte mit 38 GB/s und fuer Kopien zur GPU mit 5,55 GB/s. Sie beruecksichtigt fuer jede Entscheidung nur vorherige Zugriffe. Im Server schnitt die einfache Summe besser ab als die in der Simulation aussichtsreiche Abwertung aelterer Zugriffe.

Die Wiedergabe verwendet die sechs Aufgaben mit je 256 Tokens aus dem folgenden Abschnitt. Die 2428 Sampler-Aufrufe einschliesslich Aufwaermphase, die angewendeten Tokens, die sechs Antwort-Hashes, die 846 Pruefschritte und die 685 von 871 angenommenen Vorschlaege stimmen in allen Laeufen ueberein. Die Zeiten fuer den Austausch enthalten die Auswahl, die Kopien und die aktualisierten Zuordnungen. Der Aufwaermprompt zaehlt nicht zur Messung.

| Gleiche Tokenfolge, 64k Kontext | Laeufe | Tokens/s | Ausgabezeit | Kopien zur GPU je Lauf | Zeit fuer Wechsel |
|---|---:|---:|---:|---:|---:|
| Festes Chat-Profil, 8 Plaetze | 2 | 38,69 | 39,79 s | 0 MiB | 0 ms |
| Bisheriger Versuch, nur die letzten 48 Tokens | 1 | 39,02 | 39,47 s | 4899,5 MiB | 943 ms |
| Alte Zaehler alle 32 Tokens mit 0,65 gewichtet | 1 | 39,24 | 39,21 s | 3505 MiB | 756 ms |
| Intervall 16, Gewicht 0,9, Profil 0,1, bis zu 5 Wechsel bei Vorsprung > 0,24/8 | 1 | 38,40 | 40,15 s | 3982 MiB | 892 ms |
| Alle Zugriffe der Antwort gleich gewichtet | 2 | 39,62 | 38,92 s | 2465 MiB | 544 ms |
| Dazu CPU-Chunk 64 und Down-Prefetch 0 | 1 | 40,61 | 37,97 s | 2465 MiB | 544 ms |
| Statt der CPU-Aenderung 9 Plaetze je Schicht | 1 | 40,75 | 37,82 s | 2575 MiB | 560 ms |

Die beiden Kontrolllaeufe ergaben 38,15 und 39,23 Tokens/s. Die Auswahl nach allen bisherigen Zugriffen brachte 40,01 und 39,22 Tokens/s, im Mittel +2,39 %. Sie kopierte 49,7 % weniger Daten als der 48-Token-Versuch. Bei 66 von 1541 Aufrufen des Hauptmodells nach der Aufwaermphase haette der Sampler ein anderes Token gewaehlt als mit festem Profil. Die Wiederholungen mit und ohne CPU-Aenderung ergaben dieselbe Wahl des Hauptmodells. Vor der Wiedergabe gezogene Draft-Tokens variierten auch zwischen den beiden Kontrolllaeufen.

Im separaten Diagnoselauf stimmten bei 52 Aktualisierungen und einer weiteren beim Aufwaermen jeweils alle 120 Speicher mit 1080 Slots einschliesslich Sentinels sowie die GPU-Zuordnungstabellen mit der CPU-Vorlage ueberein. Auf denselben 538240 Expertenaufrufen in 843 kleinen Pruefschritten steigt die GPU-Trefferquote von 15,48 auf 25,20 %. Aus den GGUF-Groessen folgen 847,61 bzw. 770,88 MB unterschiedliche CPU-Gewichte pro Schritt (-9,05 %). Der Rueckgang reicht je Aufgabe von 4,25 % bei JSON bis 18,73 % bei Mathe. Eine rueckblickend optimale, pro Antwort feste Auswahl von acht Experten je Schicht haette 677,02 MB benoetigt. Diese Rechnung kennt die ganze Antwort und ignoriert Wechselkosten und CPU-Caches.

Sechs neue Aufgaben mit 68 bis 97 Eingabetokens prueften die freie Ausgabe. Jeder Lauf startete einen eigenen Server und erzeugte mit Greedy-Sampling je 256 Tokens einschliesslich des Denkanteils. Die Tabelle zeigt das arithmetische Mittel der Ausgaberaten und die Summe der vom Server gemeldeten Zeiten fuer die sechs Anfragen ohne Start und Aufwaermphase.

| Freie Ausgabe, neue Aufgaben | Tokens/s | Eingabe | Ein- und Ausgabe | Angenommene Vorschlaege |
|---|---:|---:|---:|---:|
| Fest, 8 Plaetze, Mittel der Kontrollen | 38,30 | 13,48 s | 53,67 s | 672/855 |
| Adaptiv, 8 Plaetze | 39,99 | 13,49 s | 51,97 s | 679/848 |
| Adaptiv, 8 Plaetze, CPU-Chunk 64 und Down-Prefetch 0 | 39,20 | 13,48 s | 52,76 s | 679/848 |
| Fest, 9 Plaetze | 38,87 | 13,50 s | 53,09 s | 672/855 |
| Adaptiv, 9 Plaetze | 39,16 | 13,45 s | 52,84 s | 672/852 |
| Fest, 8 Plaetze, Offload ab 128 | 37,17 | 7,03 s | 48,55 s | 663/864 |
| Adaptiv, 8 Plaetze, Offload ab 128 | 39,08 | 6,94 s | 46,39 s | 675/866 |

Die adaptive Auswahl mit acht Plaetzen war bei fuenf von sechs Aufgaben schneller als der Mittelwert der beiden Kontrollen (37,51 und 39,10 Tokens/s). Das Plus von 4,42 % umfasst auch die veraenderte Tokenfolge. Alle sechs Ausgabe-Hashes weichen von der Referenz ab. Die beiden CPU-Einstellungen erzeugten untereinander identische Ausgaben. Fuer neun Plaetze sank die Reserve im Test von 512 auf 384 MiB. Bei diesem Budget ergab die adaptive Auswahl gegenueber der festen nur +0,76 %. Mit `GGML_OP_OFFLOAD_MIN_BATCH=128` verlagert der Scheduler weniger kleine Operationen auf die GPU. Zusammen mit der adaptiven Auswahl sank die gesamte Zeit um 7,28 s (-13,6 %). Jede Variante ausser der Referenz lief einmal.

Beim urspruenglichen Vergleich mit 12 x 384 Tokens erreichte die Kontrolle `mixCtrl` 38,62 Tokens/s. Alle zwoelf Ausgabe-Hashes und die 2017 von 2602 angenommenen Vorschlaege stimmen mit `fast` vom 12.12. ueberein. Ein Systemreset unterbrach `mixBest`. Das Serverlog ist unvollstaendig und es gibt kein Ergebnis fuer den gesamten Lauf. Die Kombination mit Offload ab 128 und der laengere Prompt wurden in dieser Serie nicht mehr gemessen. Ein Gewinn von 20 % gegenueber dem Ausgangsstand von 34,46 Tokens/s ist nicht belegt.

Der Kernel meldete beim Neustart um 13:16 Uhr `Previous system reset reason [0x08000800]` (AMD Data Fabric Sync Flood, Bit 27). Die [Kernel-Dokumentation](https://docs.kernel.org/arch/x86/amd-debugging.html#random-reboot-issues) ordnet das als internen, unkorrigierten Fehler ein. Die Dienste setzten beim Start 1700 MHz fuer die Vega und einen VRAM-Offset von +1000 MHz fuer die GTX 1660 Ti. Ein kausaler Zusammenhang mit dem Reset ist nicht nachgewiesen. Die Daten gelten fuer diesen Taktzustand.

Die lokale Messreihe steht in `benchmark-results/qwen4-predict-20261213/`. `build.py` erstellt isolierte Bibliotheken auf Basis des 48-Token-Versuchs. `trials.txt` enthaelt die Serveraufrufe und `fresh.jsonl` die neuen Aufgaben. `eval.py` prueft die Wiedergabe, `validate.py` den Diagnoselauf und `compare.py` die beiden Kontrollpaare. `traffic.py selected.txt`, `breakdown.py` und `potential.py selected.txt` werten die Routerdaten aus. Das agollm-Rezept und der produktive Server blieben in dieser Runde unveraendert.

# Qwen4, Auswahl der GPU-Experten vom 2026-12-13

Auf dem Ryzen 7 4800H und der GTX 1660 Ti blieb das Budget fuer feste Experten bei maximal 600,5 MiB plus 75,06 MiB fuer Sentinel-Slots. Grundlage war das agollm-Rezept fuer Qwen4-35B-A3B UD-Q4_K_M bei 64k Kontext mit MTP, acht Threads und acht GPU-Experten je Schicht. Die Tests aenderten weder die Quantisierung noch die Zahl der gerouteten Experten. Jeder Lauf startete einen frischen Server im Performance-Profil, waermte mit einem separaten Prompt auf und erzeugte 256 Tokens je Anfrage mit Greedy-Sampling.

| Vorversuch mit Go, Python und Erklaertext | Laeufe | Mittlere Tokens/s |
|---|---:|---:|
| Bisheriges Profil | 3 | 39,23 |
| 318 feste Plaetze, je nach Schicht 4 bis 13 | 1 | 38,55 |
| Nach dem Prompt bis zu 4 Wechsel je Schicht, Profilgewicht 2 | 1 | 37,19 |
| Nach dem Prompt bis zu 8 Wechsel je Schicht, Profilgewicht 0,5 | 2 | 39,49 |
| Nach 48 verarbeiteten Tokens bis zu 2 Wechsel je Schicht | 1 | 40,29 |
| Nach 80 verarbeiteten Tokens bis zu 2 Wechsel je Schicht | 1 | 38,96 |

Die feste Umverteilung mit `tools/optimize_expert_placement.py --reference-slots 8 --objective counts --min-slots 1 --max-slots 64` verwendet dieselbe Heat-CSV wie agollm. Die Abdeckung auf dem separaten Profil `usage-heldout.csv` steigt nur von 16,27 auf 16,39 %. Fuer den Wechsel nach dem Prompt lief die vorhandene Funktion `LLAMA_EXPERT_PROMPT_REPLAN` ab 32 Eingabetokens. Die Variante fuer laufende Antworten ist ein isolierter Test-Build. Er sammelt die Expertenaufrufe der letzten 48 bzw. 80 Tokens aus den kleinen Pruef-Batches des Hauptmodells, gewichtet das bisherige Profil mit 0,25 und verwendet die vorhandene Austauschfunktion. Bei zwei Tokens pro Schritt sind 48 Tokens etwa 24 Pruefschritte. Alle Varianten mit Austausch liefen mit `LLAMA_EXPERT_PROMPT_REPLAN_PAGES=0`.

Fuer den zweiten Test blieben sechs andere Prompts aus `mix12.jsonl` uebrig (math, email, review, story, plan, json). Der erste Durchgang zeichnete die frei erzeugten Tokens und die Vorschlaege auf. Bei der Wiedergabe rechneten Haupt- und Entwurfsmodell weiter, der Test-Sampler verwendete anschliessend die aufgezeichneten Entscheidungen. Damit blieben die 846 Pruefschritte und die 685 von 871 akzeptierten Vorschlaege gleich. Die Wiedergabe misst die Zeit bei gleicher Tokenfolge. Sie eignet sich nicht zur Bewertung der Antwortqualitaet.

| Wiedergabe, 6 x 256 Tokens | Tokens/s | Ausgabezeit | Davon Expertenwechsel |
|---|---:|---:|---:|
| Bisheriges Profil, Mittel der beiden Kontrolllaeufe | 38,68 | 39,79 s | 0 ms |
| Nach dem Prompt bis zu 8 Wechsel | 38,58 | 39,90 s | 315 ms |
| Alle 48 Tokens bis zu 2 Wechsel | 39,35 | 39,22 s | 924 ms |

Der regelmaessige Austausch brachte bei gleicher Tokenfolge im Mittel +1,73 %. Die Matheaufgabe profitierte mit +4,21 Tokens/s am meisten. Bei 67 von 1573 Sampler-Aufrufen des Hauptmodells einschliesslich Aufwaermphase wich die berechnete Auswahl von der vorgegebenen ab.

| Freie Ausgabe, dieselben 6 Aufgaben | Tokens/s | Zeit fuer Ein- und Ausgabe | Gleiche Antwort-Hashes |
|---|---:|---:|---:|
| Bisheriges Profil, Mittel aus 38,52 und 39,00 | 38,76 | 51,73 s | 6/6 |
| Wechsel alle 48 Tokens | 38,85 | 51,74 s | 0/6 |
| Wechsel alle 48 Tokens, CPU-Chunk 64 und Down-Prefetch 0 | 39,34 | 51,18 s | 0/6 |

Der regelmaessige Austausch allein brachte bei freier Ausgabe +0,22 % im Mittel. Die Kombination mit den beiden CPU-Einstellungen ergab +1,51 % und sparte 0,55 s in sechs Anfragen. Beide Varianten mit Austausch lieferten untereinander gleiche Antworten und akzeptierten 684 von 873 Draft-Tokens. Pro Variante gab es nur einen Durchgang. Auf diesen kurzen Prompts ist der Vorteil zu klein und zu aufgabenabhaengig fuer eine Umstellung des agollm-Rezepts. Lange Kontexte wurden in diesem Versuch nicht gemessen.

Ein separater Diagnoselauf las nach jedem der 33 Wechsel alle Gewichte und Zuordnungstabellen zurueck. In jeweils 120 Speichern mit zusammen 1080 Slots einschliesslich der Sentinels gab es keine Abweichungen. Bei den 843 Pruefschritten mit einem oder zwei Tokens waere das feste Profil auf denselben 538240 Expertenaufrufen auf 15,48 % GPU-Treffer gekommen. Der regelmaessige Austausch erreichte 24,33 %. Die Summe der je Schritt benoetigten unterschiedlichen CPU-Gewichte sank von 847 auf 777 MB (-8,31 %). Die Schaetzung aus den GGUF-Groessen beruecksichtigt weder Cacheeffekte noch das Nachladen auf die GPU. Allein diese Wechsel uebertrugen im Wiedergabetest 4899,5 MiB. Drei breitere Pruefschritte gingen nur in die Zeitmessung ein.

Die lokalen Versuche liegen unter `benchmark-results/qwen4-experts-20261213/`. `buildperiod.py` baut die isolierte Variante aus einer Kopie von `src/llama-expert-tier.cpp`. `playback.py` ergaenzt die Wiedergabe, `trace.py` und `readback.py` die Diagnose. Das regulaere Server-Binary und die produktiven Bibliotheken blieben unveraendert. Die Laeufe mit freier Ausgabe heissen `record`, `recent`, `combo` und `base-live`. `record` zeichnet die Entscheidungen auf, `base-live` verwendet den unveraenderten Server. `play-base`, `play-48`, `play-p8` und `play-base2` messen die Wiedergabe. `checkseq.py` prueft die Folge einschliesslich der Vorschlaege. `traffic.py debug-ids.txt` und `breakdown.py` werten `play-debug` aus. Im produktiven Build steuert `LLAMA_EXPERT_PROMPT_REPLAN` den einmaligen Austausch nach dem Prompt.

# CPU-Experten auf dem Ryzen 7 4800H vom 2026-12-13

Qwen4-35B-A3B UD-Q4_K_M lief im Performance-Profil mit der GTX 1660 Ti und dem agollm-Rezept vom 12.12. bei 64k Kontext, acht Threads und acht GPU-Experten je Layer. Zwei Einstellungen beschleunigten die CPU-Experten zusammen. Mit `LLAMA_EXPERT_CPU_CHUNK=64` verteilt die Down-Projektion ihre 2048 Zeilen dynamisch auf 32 Arbeitspakete. Mit `LLAMA_EXPERT_CPU_DOWN_PREFETCH=0` entfallen die expliziten Prefetches dieser Gewichte.

| Qwen4, je 3 kurze Prompts mit je 256 Ausgabetokens | Decode in Tokens/s | Promptzeit gesamt | Gleiche Antwort-Hashes |
|---|---:|---:|---:|
| Bisher (128 Zeilen, Prefetch 4), Lauf A1 | 39,29 | 5,96 s | Referenz |
| 64 Zeilen, Prefetch 0, Lauf B1 | 39,70 | 5,96 s | 3/3 |
| 64 Zeilen, Prefetch 0, Lauf B2 | 39,68 | 5,98 s | 3/3 |
| Bisher, Lauf A2 | 38,94 | 5,97 s | 3/3 |
| Bisher plus `LLAMA_EXPERT_CPU_ASYNC=1` | 37,57 | 5,98 s | 3/3 |
| Bisher plus `GGML_OP_OFFLOAD_MIN_BATCH=128` | 38,16 | 2,95 s | 0/3 |

Der Vergleich A-B-B-A ergibt im Mittel 39,12 bzw. 39,69 Tokens/s (+1,46 %). In jedem dieser vier Laeufe akzeptierte das Modell 343 von 422 Draft-Tokens. Die Pruefung eines Vorschlags sank im Mittel von 41,75 auf 41,07 ms. Die hoehere Offload-Schwelle im separaten Versuch halbierte die Promptzeit fuer Eingaben von 52 bis 70 Tokens. Sie aenderte alle drei Antworten und die Draft-Annahme (332 von 431).

Beim groesseren Vergleich mit `mix12.jsonl` und je 384 Ausgabetokens erreichten 64 Zeilen und Prefetch 0 in zwei Laeufen 38,45 und 38,43 Tokens/s (`mix-blk`, `mix-blk2`). Das Mittel von 38,44 lag 1,82 % ueber der dazwischen gemessenen Referenz mit 37,75 (`mix-ref`) und 0,25 % unter den 38,53 vom 12.12. (`fast`). Vor `mix-ref` lief nach dem Modellwechsel ein eigener Aufwaermdurchgang (`warmback`). Beide Varianten lieferten bei allen zwoelf Anfragen dieselben Antwort-Hashes und jeweils 2017 von 2602 akzeptierte Draft-Tokens. Die Streuung der Referenz ist groesser als der gemessene Vorteil. Das agollm-Rezept bleibt bei 128 Zeilen und Prefetch 4.

Die separate Zeitmessung mit `LLAMA_EXPERT_TIMING=1` ergab im Mittel ueber 328 Schritte 23,81 ms pro Schritt fuer die CPU-Experten aller 40 Layer. Davon entfielen 14,19 ms auf Gate/Up, 8,87 ms auf Down und 0,35 ms auf Aktivierung und Quantisierung. Das Profiling erzwingt zusaetzliche Synchronisation und blieb bei den Durchsatzmessungen aus.

Bei 152 aufgezeichneten Zwei-Token-Schritten (einschliesslich Aufwaermphase) liefen je Layer im Mittel 13,70 von 16 Expertenaufrufen auf der CPU. Sie brauchten 11,10 verschiedene CPU-Experten. Aus den GGUF-Tensorgroessen ergeben sich im Mittel 875 MB unterschiedliche Gewichte pro Schritt.

Auf einem Ausschnitt von 32 Schritten mit je 837 MB im Mittel dauerte das reine Lesen einer Adresse je 64-Byte-Cachezeile 20,36 ms (41,1 GB/s). Der komplette CPU-Operator mit denselben Gewichten, aufgezeichneten Experten-IDs und synthetischen Eingaben brauchte mit 64 Zeilen und Prefetch 0 im Median 21,84 ms. Die Bandbreite ist eine Schaetzung aus den Tensorgroessen und der Laufzeit. Mit nur dem ersten Token jedes Schritts sank die Zeit des Operators von 13,32 auf 13,03 ms. Die CPU-Ergebnisse blieben jeweils bitgleich. Mehr als acht Threads, zusaetzliche Prefetches und spezialisierte AVX2-Schleifen fuer zwei Tokens brachten keinen stabilen Vorteil.

Qwen3.6-35B-A3B nutzt im agollm-Rezept bereits 64 Zeilen und Prefetch 0. Der installierte Worker mit LoRA und DFlash lieferte nach dem Modellwechsel zuerst 38,10 Tokens/s. Bei warmem Dateicache ergaben zwei Laeufe mit `OMP_PLACES=cores OMP_PROC_BIND=close` im Mittel 40,18 Tokens/s und die zwei folgenden ohne Bindung 40,21 Tokens/s. Alle sechs Antwort-Hashes und Draft-Zahlen stimmten ueberein. Eine feste Kernbindung brachte hier keinen messbaren Gewinn.

Die lokalen Daten liegen unter `benchmark-results/cpu-moe-20261213/`. Das unten beschriebene `mbench.py` lief mit `--prompts go,code,essay --tokens 256 --repeats 1 --chat --warmup-prompt "Nenne drei Farben."` und einem frischen Server pro Lauf (Qwen3.6 mit 192 Tokens). Die Einstellungen und Ergebnisse stehen in `runs/live-*` und `runs/q36-*` jeweils in `env.json` und `summary.json`. `phases.py`, `traffic.py`, `replay.cpp`, `read.cpp`, `grid3.jsonl` und `read.log` dokumentieren die separaten CPU-Messungen.

# Qwen4-35B-A3B auf der GTX 1660 Ti vom 2026-12-12

Gemessen auf dem Ryzen 7 4800H im Performance-Profil mit dem lokalen agollm-Rezept fuer UD-Q4_K_M, 65536 Kontext, f16-KV, Batch und Ubatch 2048, acht CPU-Threads und acht GPU-Experten je Layer. Jeder Durchgang startet einen frischen Server, waermt mit einem separaten Prompt auf und erzeugt einmal 384 Tokens je kurzem Prompt aus `mix12.jsonl` mit Greedy-Sampling. So kennt ngram-mod die Antworten beim Start noch nicht. Die Tabelle zeigt das arithmetische Mittel der zwoelf Decode-Raten.

| Lauf | Tokens/s | Aenderung | Gleiche Antwort-Hashes |
|---|---:|---:|---:|
| Ausgangsstand `e2161a870` | 34,46 | | |
| Neue Engine, gleiches Rezept | 35,47 | +2,9 % | 12/12 |
| Neue Engine mit Laufzeitabstimmung | 38,53 | +11,8 % | 12/12 |

Die angestrebten 41,35 Tokens/s (+20 %) wurden nicht erreicht. Mit Laufzeitabstimmung waren alle zwoelf Decodes schneller als auf dem Ausgangsstand. Fuer die insgesamt 4608 Ausgabetokens sank die Decode-Zeit von 133,89 auf 119,75 s. Die Promptzeit stieg von 21,49 auf 23,61 s. In allen drei Laeufen wurden 2017 von 2602 Draft-Tokens akzeptiert. Die Zahlen gelten fuer je einen Durchgang pro Einstellung mit kurzen Prompts. Der Durchsatz bei gefuelltem Kontext wurde hier nicht gemessen.

- CUDA verteilt bei der Zwei-Token-Pruefung die 260 Zeilen der Q8_0-Projektion auf 260 statt 33 Bloecke. Der letzte Block liest damit nur gueltige Gewichtszeilen. Ein Block mit einem einzelnen Warp braucht keine Barriere fuer die Teilsummen anderer Warps. Der warme Mikrobenchmark (K=8192, M=260, N=2, Median aus sieben Messungen mit je 140 Graphen) faellt von 21,7 auf 13,1 us. Bei M=1024 kostet eine Zeile pro Block dagegen 46 statt 35 us. Deshalb bleibt es dort bei acht.
- Bei MOE_COLD schreibt jede berechnete Kombination aus Token und Slot genau eine Ausgabespalte. Nur ausgelassene Spalten werden genullt. Nur aktive Experten brauchen initialisierte Arbeitszaehler. Treffen beide Tokens denselben Experten, verwendet er jetzt dieselbe Zeilenzahl pro Arbeitspaket wie bei einem Token.
- Der Server kopiert den Sampler vor der Pruefung nur, wenn die maximale Ruecknahme eine Wiederherstellung aus dem Checkpoint erfordern kann. Bei einem Draft-Token reicht der vorhandene rekurrente Zustand.

Fuer den zusaetzlichen Test mit Laufzeitabstimmung wurden die folgenden Werte im Serverprozess gesetzt. Am Q6_K-Ausgabekopf des Drafts (K=2048, M=248320, N=1) bringen vier statt zwei Zeilen pro Block im Mikrobenchmark 1,64 statt 1,84 ms. GPU-Sampling kann bei kurzen Eingaben die Promptzeit erhoehen. Bei anderen Samplern oder Seeds sind die Antworten nicht notwendigerweise identisch.

```sh
export OMP_PLACES=cores OMP_PROC_BIND=close
export LLAMA_MTP_CATCHUP_KV_ONLY=2 GGML_CUDA_MMVQ_Q6_K_NCOLS1_ROWS=4
export LLAMA_EXPERT_CPU_CHUNK=128 LLAMA_EXPERT_CPU_MULTI_ROW=1
export LLAMA_ARG_BACKEND_SAMPLING=1
```

Die lokalen Messdaten liegen unter `benchmark-results/qwen4-decode-20261212/`. Die Verzeichnisse `runs/ref1`, `runs/final` und `runs/fast` enthalten die Startparameter, das Serverlog und die Ergebnisse pro Prompt. Das lokale Skript `benchmark-results/qwen4-35b-a3b-20261204/tools/mbench.py` lief mit `--tokens 384 --repeats 1 --chat --warmup-prompt "Nenne drei Farben."` und dem Korpus `data/mix12.jsonl`. Fuer dieses Skript die Werte oben einzeln mit `--env NAME=WERT` uebergeben, da es die Umgebung aus dem Rezept aufbaut.

Alle 20 CUDA-Matrizentests im Mikrobenchmark liefern bytegleiche Ausgaben. Die beiden neuen Faelle in `test-backend-ops` laufen auf der GTX 1660 Ti unter Compute Sanitizer ohne Speicherfehler. Der separate Editiertest `edit_go` mit laengeren ngram-mod-Drafts (512 Ausgabetokens, gleiches Rezept) ergibt 48,36 bzw. 49,19 Tokens/s, denselben Antwort-Hash und jeweils 405 von 413 akzeptierte Draft-Tokens.

# Qwen4, Qwen3.6, Clover: MTP-Catch-up nur K/V, Lend mit Warm-Slots, Restore ueber Pinned-Puffer, PLE-Zeilen parallel vom 2026-12-10

**Ergebnis: Qwen4 prefillt mit beiden Knoepfen bei 4k Tokens mit 510 statt 269 t/s (+89 %), bei 19,5k mit 414 statt 236 (+75 %), bei 55k mit 304 statt 169 (+80 %); der Decode bleibt gleich (12 kurze Prompts: gleiche SHAs, gleiche Draft-Zahlen). Neuer Text liest zufaellige Zeilen der 10,7-GiB-PLE-Tabelle, die nicht neben den Experten in den Page-Cache passt; bisher faultete ein einziger Thread sie mit 4 KiB nach. Mit get_rows auf allen Threads und Zeilen-Hints kostet die kalte Tabelle im 19,5k-Prefill 3 % statt 47 %, und der Decode neuer Prompts steigt von 33,1 auf 35,9 t/s. Der K/V-only-Catch-up schreibt einen bit-identischen Draft-Cache (Hash ueber den ganzen MTP-Cache nach jedem Prefill-Batch, 5 Laeufe off/an/an+Lend gleich). Qwen3.6 und Clover nehmen ihre Prefetch-Slots jetzt aus dem Hot-Store und laufen dafuer wieder mit W8 statt W4: Prefill gleich oder besser (Qwen3.6 4k 408 -> 421, 19,5k 398 -> 424), Decode +1,2 % bzw. +2,4 %.**

| Qwen4 Prefill t/s (Greedy, 64 Tokens) | aus | nur K/V | nur Lend (3 Slots) | beide |
|---|---|---|---|---|
| 2,4k Tokens | 218 | - | - | 333 |
| 4k Tokens | 269 | 325 | 386 | 508-513 |
| 19,5k Tokens | 236,5 | 283 | 317 | 409-414 (kalte PLE-Tabelle: 295, mit PLE-Knoepfen 418) |
| 55k Tokens | 169 (Rezept 2026-12-06) | - | - | 304 |

- **K/V-only-Catch-up (`LLAMA_MTP_CATCHUP_KV_ONLY`, Default 0).** Der Draft liest aus dem Catch-up nur die K/V-Zeilen der MTP-Schicht (bei Qwen4 auch die Roh-Indexer-Keys); Attention, MoE (blk.40 komplett auf der CPU) und LM-Kopf liefen bisher fuer jeden 8-Zeilen-Chunk umsonst. Mit 1 fordern die Catch-up-Decodes keine Ausgaben an, und `graph_mtp` (qwen4exp, qwen35moe) baut dann nur die K/V-Projektionen mit denselben Ops in derselben Reihenfolge. 2 kuerzt zusaetzlich FFN und Kopf eines Draft-Decodes mit Catch-up-Zeilen auf die Ausgabezeilen (Decode +1,7 / -0,2 %, Rauschen; nicht im Rezept). `LLAMA_MTP_KV_HASH=1` (Debug) loggt nach jedem grossen Catch-up einen Hash des Draft-Caches.
- **Der vermeintliche Nichtdeterminismus von K/V-only war Grundrauschen.** Der erste Request eines frischen Servers ergibt in allen Laeufen denselben Cache-Hash, mit und ohne Knopf. Der zweite Request (mbench: Warmup, dann Messung, beide ohne Prompt-Cache) ergibt in jedem Lauf einen anderen Hash, auch ohne Knopf und auch mit allen Async-Scheduler-Knoepfen oder Kernel-Reuse-Knoepfen aus (`steps-max1`, `steps-max2`). Daher kippen lange Antworten (19,5k, 384 Tokens) zwischen zwei Ausgaben, egal mit welchem Knopf.
- **Lend mit Warm-Slots.** `LLAMA_EXPERT_LEND_PARTIAL` braucht keinen statischen Tier mehr, nur keine Adaption. Die Wiederherstellung schreibt nach der veroeffentlichten LUT (`lut_host`, feste und Warm-Slots), vor dem ersten Verleihen werden laufende asynchrone Warm-Kopien abgewartet, und jeder Tier-Schreibzugriff auf einen Store (Warm-Upload, Warm-Kopie, Repin) holt verliehene Regionen vorher zurueck. Breite Graphen nehmen keine Warm-Experten auf. Readback: 0 Abweichungen in 49 Pruefungen (Qwen4 bis 55k: 15, Qwen3.6 W8: 10, Clover W8: 24).
- **Qwen3.6/Clover.** Bisher W4 plus zwei eigene Slots (2026-11-09, Prefill +15-28 %, Decode -4-5 %). Jetzt W8 plus drei geliehene Slots aus 8 Regionen (1802 MiB): Qwen3.6 Prefill 4k 421 (3 Slots) / 417 (5) / 412 (8) statt 408, 19,5k 424 statt 398; Decode 12 Prompts 39,7/40,1 statt 39,2/39,6. Clover Prefill 420/423 statt 419/421, Decode 33,6 statt 32,8. W auto waehlt 12 und laeuft beim 2752-Token-Prefill-Puffer ins OOM.
- **Restore ueber Pinned-Puffer (`LLAMA_EXPERT_LEND_RESTORE_STAGED`, Default 0).** Zwei 32-MiB-Pinned-Puffer auf eigenem Stream, CPU-Kopie und DMA ueberlappt: Qwen4 38 statt 57 ms je 212-MiB-Region (114 statt 170 ms je Prefill), Qwen3.6/Clover 28,5 statt 41 ms je 227 MiB.
- **Langsame Ubatches = kalte PLE-Zeilen (`GGML_CPU_GET_ROWS_MT_MIB`, `GGML_CPU_GET_ROWS_WILLNEED_MIB`, beide Default 0).** Manche Prefills liefen mit ~6,5 statt ~4,1 s je 2048er-Ubatch, die GPU stand bei 33 W. Pro Ubatch ein Schub von ~16k Major Faults (~66 MB in 4 KiB, 33 MB/s, ein Thread im I/O-Wait). Quelle: `per_layer_token_embd.weight` (10,7 GiB IQ4_NL, 160 Mio. gehashte n-Gramm-Zeilen, die ganze zweite GGUF-Datei). Sie liegt wegen `LLAMA_MMAP_RANDOM_MIN_MIB` ohne Readahead auf der CPU, und ggml-cpu rechnet GET_ROWS mit `n_tasks = 1`. Experten (19,3 GiB) plus Tabelle passen nicht in 31 GB RAM; jede Textstelle trifft eigene Zeilen, die Benchmarks mit wiederholtem Prompt waren nur deshalb schnell. Ein WILLNEED-Vorlauf fuer die Experten-Kopien des Schedulers (A/B/A/B, `steps-max4`) aenderte nichts und wurde wieder entfernt. Neu: get_rows aus Quellen ab N MiB auf allen Threads, und jeder Thread gibt vorher `MADV_WILLNEED` fuer die Seiten seiner Zeilen, so sind alle Reads gleichzeitig unterwegs. Messung mit vor jedem Serverstart verdraengter Tabelle (`tools/evict_tensor.py`, `steps-max5`): 19,5k-Warmup-Prefill 62,4 s (Rezept) / 52,8 s (nur Threads) / 44,1 s (Threads + Hints), warm 42,6-42,9 s; Major Faults 204k / 201k / 42. Decode, 12 neue Prompts x 128 Tokens: 33,1 -> 35,9 t/s kalt. Kalt gegen warm nur auf frischen Servern vergleichen (`steps-max6`): mit den Knoepfen 35,0 kalt gegen 35,3 warm (Rauschen, pro Prompt +-10 %; Split-Zeiten pro Graph gleich), ohne 32,4 gegen 33,6. Die 41 t/s des zweiten Durchgangs in max5 waren kein warmer Cache: ngram-mod behaelt seine Tabelle ueber Requests und kannte die Texte des ersten Durchgangs (math 60/66 -> 116/116 Drafts, gleiche Ausgaben). Ein spaeterer PLE-Lookup hinter Layer 0 (nur Layer 1 liest PLE) koennte den Rest verstecken, lohnt bei <= 1 % aber nicht. Achtung: `tools/sw.py` mittelt rep >= 1, mit ngram-mod im Rezept sind das Durchgaenge mit Draft-Gedaechtnis (A/B fair, absolute Zahlen fuer neuen Text zu hoch). Rezept: beide Knoepfe 1024.
- **Qwen4-Decode fuer neuen Text, frische Server (`steps-dec1`).** Je Messung ein frischer Server, ein Durchgang, Warmup-Text ausserhalb der Korpora (`mbench --warmup-prompt`). 12 Prompts x 384 Tokens: Rezept 34,56 / 34,10 / 35,29 t/s (drei Server, der erste mit verdraengter PLE-Tabelle), nur MTP 35,24; ngram-mod schlaegt auf neuem kurzem Text fast nichts vor (Draft-Zahlen bei 11 von 12 Prompts gleich). Edit-Korpus 768 Tokens: 39,24 gegen 35,67 nur MTP (+10 %, edit_go 49 gegen 36); die 38,6 aus v14 waren nicht aufgeblaeht, weil der Edit-Prompt selbst ngram-mod fuettert. Nach 30k-Prompt 32,56 t/s (Prefill 359), nach 62k 31,67 (284). Routing `tokens_per_second` 32 -> 33 (agollm).

# Qwen4-35B-A3B: Prefetch-Slots aus den Teil-Stores (`LLAMA_EXPERT_LEND_PARTIAL`) vom 2026-12-09

**Ergebnis: Der Prefill laeuft mit drei geliehenen Prefetch-Slots bei 4k Tokens mit 384 statt 269 t/s (+43 %), bei 19,5k mit 320 statt 236 t/s (+36 %). S bleibt 8, der VRAM-Spitzenwert bleibt 5528 MiB, der kurze Decode ist unveraendert. Bisher hatte Qwen4 keinen Prefetch-Slot, weil jeder eigene Slot (210 MiB) das Hot-Set verkleinert haette. Jetzt leihen die Hot-Stores der Teil-Layer ihren Speicher waehrend des Prefills, und vor dem naechsten Graphen, der sie liest, werden sie aus den Host-Gewichten wiederhergestellt (57 ms je Region, also 0,17 s je Prefill).**

| Prefill t/s (Sweep lend2/lend3, Greedy) | aus (Rezept, 0 Slots) | an, 2 Slots | an, 3 Slots |
|---|---|---|---|
| 300 Tokens | 92,1 | - | 91,2 (-1 %) |
| 600 Tokens | 148,3 | - | 168,7 (+14 %) |
| 1.124 Tokens | 205,5 | - | 281,0 (+37 %) |
| 4.070 Tokens (zwei Laeufe je Arm) | 269,1 / 269,7 | 331,6 (+23 %) | 384,5 / 384,2 (+43 %) |
| 19.530 Tokens | 236,4 (82,6 s) | 282,9 (+20 %) | 320,4 (+36 %, 61,0 s) |
| 12 kurze Prompts, Decode (2 Runden) | 32,27 / 31,72 | - | 31,90 / 31,48 (gepaart -0,75 % +- 1,0 %, Rauschen) |

- **Ablauf.** Prompts ab 128 Tokens (`GGML_SCHED_PREFETCH_MIN_IDS` 4) laden ganze Experten-Tensoren auf einem zweiten Stream in die Slots. `LLAMA_EXPERT_LEND_PARTIAL=1` schneidet die Teil-Stores eines Tiers ohne Adaption (seit 2026-12-10 auch mit Warm-Slots, siehe oben) in Laeufe benachbarter Stores, je mindestens so gross wie der groesste Host-Experten-Tensor. Bei S 8 sind das 3 Regionen mit zusammen 636 MiB, 114 von 120 Stores. Der Scheduler nimmt seine Slots dann nur aus diesen Regionen (`ggml_backend_sched_set_prefetch_borrow_only`): kein eigener Slot-Puffer, keine Slot-0-Bindung, der Compute-Puffer bleibt wie ohne Prefetch, also bleibt auch S gleich. Vor jedem Ubatch mit hoechstens `LLAMA_EXPERT_TMAX` Tokens (in jedem Kontext, also auch beim MTP-Draft und bei wiederverwendeten Graph-Plaenen) gibt `llama_expert_tier::begin_ubatch` die Regionen zurueck: der Scheduler synchronisiert, die Stores werden synchron neu beschrieben. Liest ein breiter Graph doch einen Store (Zeilen der letzten Schicht auf die Ausgaben gekuerzt), wird dessen Region nie mehr verliehen.
- **Korrektheit.** `LLAMA_EXPERT_LEND_VERIFY=1` liest jede Region vor und nach der Wiederherstellung zurueck: vorher 323-395 abweichende Slots je Region, danach 0 (10 Pruefungen, 4k und 19,5k). Greedy-SHA identisch, wo die Basis selbst deterministisch ist: 12/12 kurze Prompts in zwei Runden, 1k, 300 und 600 Tokens in jeder Wiederholung, 4k mit 64 Tokens. Lange Prompts mit 384 Tokens sind schon ohne Knopf nicht reproduzierbar (zwei identische Basislaeufe bei 4k: verschiedene SHA), dort taugt der SHA-Vergleich nicht.
- **Kosten.** Die Wiederherstellung kostet 57 ms je 212-MiB-Region (3,7 GB/s aus dem gemappten Modell). Sie faellt nach dem ersten Token an, verzoegert also den zweiten Token um 0,17 s (3 Slots) bzw. 0,11 s (2 Slots). Bei 300 Tokens bringt das Leihen nichts, kostet aber auch nichts Messbares.
- **Knoepfe.** `LLAMA_EXPERT_LEND_PARTIAL` (Default 0) zusammen mit `GGML_SCHED_PREFETCH_EXPERTS` (2 oder 3; bei S 8 gibt es genau 3 Regionen). `LLAMA_EXPERT_LEND_VERIFY` (Default 0) ist nur zur Pruefung. Messungen: `benchmark-results/qwen4-35b-a3b-20261204/steps-lend1..3.txt`, `lend1..3.out`.

# Qwen4-35B-A3B: Hot-Set im MTP-Verify, Q6_K-Requant beim Laden, Qwen3.6-Knoepfe und ngram-Drafts vom 2026-12-06

**Ergebnis: Auf 12 gemischten Prompts laeuft Qwen4 mit 32,7 statt 29,7 t/s (+10 %). Nach einem 30k-Prompt sind es 31,6 statt 27,6 (+15 %), nach 62k 31,2 (frueher 27,7 nach 55k). Die ngram-mod-Kopierdrafts vor dem MTP-Draft bringen auf dem Edit-Korpus 38,0 statt 31,6 t/s (+20 %), auf den Edits allein +21 bis +43 %. Code und Prosa verlieren nichts. Die Endkonfiguration heisst hier FA2. Die +20 % werden also bei Edits und langem Kontext erreicht, bei kurzen gemischten Prompts nicht. Preis: KLD 0,0348 statt 0,0330 gegen die Upstream-Logits (Upstream-Eigenrauschen 0,025-0,033). Hauptlever ist `LLAMA_EXPERT_TMAX=2`: Bisher liefen die 2-Token-Verify-Batches des MTP an den heissen Experten vorbei.**

| 12 gemischte Prompts x 384 Tokens, verschachtelt (Sweep 11) | S | Runde 1 | Runde 2 | Mittel | Schritt |
|---|---|---|---|---|---|
| Rezept bisher (TMAX 1) | 8 | 30,91 | 28,42 | 29,66 | 59,6 ms |
| **FA2**: TMAX 2 + Requant + Knoepfe, f16-KV | 10 | 32,32 | 33,04 | **32,68 (+10,2 %)** | 54,5 ms |
| FB5: wie FA2, dazu q8_0-KV | 15 | 33,29 | 33,93 | 33,61 (+13,3 %) | 52,8 ms |

| Decode nach langem Prompt | 30k (2 Wdh.) | 62k (1 Wdh.) |
|---|---|---|
| Rezept bisher | 27,59 (pp 198) | 27,7 nach 55k (Messung 2026-12-04) |
| **FA2** (S 10) | **31,60** (pp 201) | **31,24** (pp 172) |
| FA2 mit Reserve 384 MiB (S 11) | - | 32,50 |
| FB5 (q8_0-KV, S 15) | 28,69 | 24,97 |

| Edit-Korpus, 4 Prompts x 1536 Tokens (Sweep 12) | edit_go | edit_ts | code | prose | Mittel |
|---|---|---|---|---|---|
| Rezept bisher, Wdh. 0 / 1 | 32,9 / 33,1 | 32,9 / 32,9 | 29,2 / 31,6 | 28,9 / 31,5 | 31,61 |
| **FA2 + ngram-mod**, Wdh. 0 / 1 | 44,5 / 49,6 | 36,6 / 43,2 | 31,7 / 32,9 | 32,9 / 32,3 | **37,96 (+20 %)** |

Wiederholung 1 profitiert beim ngram-Pool von der Ausgabe aus Wiederholung 0. Fuer neue Edits ist Wiederholung 0 die ehrlichere Zahl: +35 % edit_go, +11 % edit_ts. Kontrolllauf mit dem fertigen Rezept ohne Zusatz-Env, 768 Tokens: 38,6 t/s, S 10, Requant 0,94 s aus dem Cache.

| KLD gegen Upstream-Logits (`llama-perplexity`, ctx 4096) | KLD | gleicher Top-Token |
|---|---|---|
| Fork bisher | 0,0330 | 91,0 % |
| **output.weight + Shared-Experten Q6_K (eingebaut)** | **0,0348** | 90,3 % |
| nur output.weight Q6_K / nur Shared-Experten Q6_K | 0,0336 / 0,0341 | 90,5 / 90,7 % |
| nur Attention Q6_K / nur Hyper-Connections Q6_K | 0,0425 / 0,0431 | 90,1 / 90,1 % |
| alle dichten Tensoren Q6_K / Q5_K | 0,0507 / 0,0977 | 89,1 / 85,3 % |
| alle Q6_K, output Q4_K | 0,0616 | 85,8 % |
| q8_0-KV | 0,0324 | 91,2 % |

- **TMAX 2.** `LLAMA_EXPERT_TMAX` ist die groesste Batchgroesse, die ueber die Tier-Stores (heisse Experten auf der GPU, `moe_cold` auf der CPU) laeuft. Mit MTP n_max 1 ist fast jeder Ziel-Decode ein 2-Token-Verify. Mit TMAX 1 lief der durch das normale CPU-`mul_mat_id`, das Hot-Set lag brach. TMAX 17 fuer die ngram-Verify-Batches verliert (Edit-Korpus 37,9 gegen 39,1 t/s).
- **Requant beim Laden (`LLAMA_TENSOR_REQUANTIZE`, neu im Loader).** Format `regex=typ,...`, z. B. `^output\.weight$|blk\.[0-9]+\.ffn_(gate|up|down)_shexp\.=q6_K`. Es gilt nur fuer Tensoren, die auf einem Nicht-Host-Puffer landen. Uebersprungen werden `_exps`, duplizierte Tensoren, Typen mit imatrix-Pflicht, nicht teilbare Zeilen und jede Hochkonvertierung (Zielzeile nicht kleiner). Die Konvertierung laeuft mehrfaedig (`LLAMA_TENSOR_REQUANTIZE_THREADS`, 0 = alle Kerne) und wird in `LLAMA_TENSOR_REQUANTIZE_CACHE` abgelegt (Default `~/.cache/llama.cpp/requant`, `0` = aus). Der Dateiname traegt einen 64-bit-Hash ueber Quelldaten und Metadaten. Geschrieben wird ueber eine Temp-Datei mit Zufallsnamen und `rename`. Eingebaut: 121 Tensoren 643 -> 496 MiB, aus dem Cache in 0,85-0,94 s, ohne Cache ~2,5 s. Das frei werdende VRAM hebt das Auto-Fit von S 8 auf 10. Die alte Variante nur fuer output.weight (`LLAMA_OUTPUT_REQUANTIZE`, CPU-Platzierung) ist ersetzt, ihr Patch liegt unter `benchmark-results/qwen4-35b-a3b-20261204/output-requant-llama-model.patch`.
- **Die Qwen3.6-/Ling-tiny-Knoepfe (auf Wunsch geprueft).** Bitgleich und uebernommen. Sweep 1 (Schrittzeit gegen Basis): Concat-Fusionen -1,9 %, GDN-Fusionen -1,4 %, q8_1-Wiederverwendung -1,0 %, MoE-Fusionen -0,6 %. Sweep 3: MMVQ-Zeilenzahlen -2,1 %, `LLAMA_GRAPH_SMALL_*` -1,4 %. Schlechter und draussen: das Qwen3.6-Paket aus Warm-Slots, BW-Profil, async Prefetch, Reserve 250 und Adapt ohne CUDA-Graphs (+2,2 %), dazu CPU-Row-Reuse/Multi-Row und Alloc-Shrink (+2,5 %). Threads 16 kosten +6,6 %, 12 bringen nichts Messbares, es bleibt bei 8.
- **MTP-Catch-up aufschieben (`LLAMA_MTP_DEFER_PROCESS`, `LLAMA_MTP_DEFER_MAX`).** Kleine Ziel-Batches decodieren ihre MTP-Catch-up-Zeilen nicht sofort, sie gehen in den naechsten Draft-Decode. Fehler gefunden: Zeilen vom Ende der vorigen Anfrage blieben stehen. Der Flush vor dem ersten Prefill-Batch der neuen Anfrage setzte Positionen ueber deren Anfang, also "inconsistent sequence positions" zweimal je Anfrage, und die Ausgabe wich ab. Jetzt verwirft jeder Batch die zurueckgestellten Zeilen ab seiner ersten Position. Danach gibt es keine Fehlermeldung mehr, die Ausgaben mit und ohne Aufschub sind gleich (12/12 SHA). Verschachtelter A/B mit FA2 (Sweep 13): 32,85 / 32,46 gegen 31,68 / 31,71 t/s, Schritt -2,9 %.
- **q8_0-KV.** Sie ist KLD-neutral und gibt S 15, kurz +3 %. Der Decode wird aber bei langem Kontext langsamer, auch mit `GGML_CUDA_FA_QUANT_TILE_MIN_KV=1024`: 30k -9 %, 62k -20 %. Qwen4 implementiert mit langen Kontexten, deshalb bleibt f16.
- **VRAM-Reserve.** 250 MiB fuehrt zu OOM im ersten 30k-Ubatch (f16) bzw. bei 52k (q8_0). 384 MiB lief mit 62k (S 11; 32,5 gegen 31,2 t/s ist eine Einzelmessung und liegt im Rauschen). Das Rezept setzt 512 ausdruecklich.
- **Weitere Absagen.** Hugepages/THP: Ein Mikrobenchmark der kalten Expertenlesung zeigt ~40 GB/s mit und ohne, perf zeigt keinen dTLB-Engpass. Reduzierter Vokabular-Kopf fuer den Draft, MTP n_max 2 und output Q4_K brachten ebenfalls nichts.
- **Wohin die Zeit jetzt geht.** nsys eines Decode-Schritts: je Layer ~1,05-1,2 ms. Die CPU rechnet die kalten Experten ~0,5 ms, waehrend die GPU nach dem Hot-Expert-Graph wartet. Danach rechnet die GPU Kombination, Attention und Router des naechsten Layers (~0,28 ms Sync), und die CPU wartet auf das Routing. Kopien ~50 us (H2D 128 KiB, D2H 16 KiB). Die Abhaengigkeit Router -> kalte Experten serialisiert CPU und GPU. Mehr Ueberlappung braeuchte vorhergesagtes Routing; das ist nicht versucht.
- **ngram-mod-Drafts.** `ngram-mod,draft-mtp` mit n-match 16, n-min 8, n-max 16 wie bei Qwen3.6. Mit ngram-Drafts unterscheiden sich die Greedy-Ausgaben zwischen Wiederholungen (2 SHA je Prompt): Die Verify-Batchgroesse wechselt und mit ihr der Rechenweg (Tier-Store bis 2 Tokens, sonst `mul_mat_id`).

Einbau: agollm `config/llama/qwen4-35b-a3b.yaml` setzt alle Knoepfe ausdruecklich (TMAX 2, Reserve 512, Requant samt Cache und Threads, MTP-Aufschub, 25 CUDA-/Graph-Knoepfe, ngram-mod-Args), Routing 32 t/s. Die Tests in `internal/config`, `internal/routing` und `internal/catalog` bestehen. Tool-Batterie mit dem fertigen Rezept auf dem Fork: 24/24 (2 Seeds, 3,4-3,7k Tokens, 172-185 s) und schwer 18/18 (3 Seeds, 3,7-4,4k Tokens, 174-200 s). `lib_dir` zeigt direkt auf `build-main-sm75`, eine Worker-Kopie gibt es nicht. Code im Fork (uncommitted): `src/llama-model-loader.{h,cpp}` (Requant) und `common/speculative.cpp` (MTP-Aufschub und Korrektur).

Messprogramme und Belege: `benchmark-results/qwen4-35b-a3b-20261204/` (`steps-sweep1..15.txt`, `sweep*.out`, `tools/sw.py`, `prof/` mit nsys-Bericht, TLB-/Bandbreitenmessung, `tools/bw/`), KLD-Logs `benchmark-results/qwen4-port/kld-s{5,7,9}-*.log`.

# Ling-3.0-flash: Experten in Q3_K, DSpark-Draft und Layer-voraus-Prefetch vom 2026-11-14

**Ergebnis: Eine Mischdatei mit den gerouteten Experten aus Q3_K_S und allem anderen aus Q4_K_M (52,7 statt 72,5 GiB) laeuft mit 14,3 t/s Decode gegen 7,5-8,4 t/s (A/B/A/B, Page- und SSD-Cache vor jedem Arm geleert), nach einem 5,2k-Prompt mit 12,4 gegen 7,6 t/s, dessen Prefill mit 38,7 gegen 29,1 t/s. Preis: KLD 0,095 gegen Q4_K_M, gleicher Top-Token 91,3 %. Der DSpark-Draft von inclusionAI laeuft (80-90 % Akzeptanz bei 3 Tokens), verliert aber auf beiden Dateien 5-10 %, ebenso der Layer-voraus-Prefetch auf der Mischdatei. Eingebaut: das agollm-Rezept `ling-3-flash` und `start-ling-3-flash.sh` laden die Mischdatei (Entscheidung des Nutzers).**

| Decode, 3 Prompts x 192 Greedy-Tokens, ctx 8192, kalter Cache | Runde 1 | Runde 2 | fehlende Slabs |
|---|---|---|---|
| Q4_K_M (Rezept) | 8,36 | 7,49 | 21,4 / 22,4 % |
| Mischdatei `expq3k` | **14,28** | **14,31** | 13,2 / 13,4 % |
| reines Q3_K_S (ohne SSD-Cache-Leerung, Basis dort 8,75) | 13,64 | 14,43 | 14,2 / 13,4 % |

| Auf der Mischdatei, verschachtelt, nur Page-Cache geleert | Runde 1 | Runde 2 |
|---|---|---|
| ohne Zusatz | 13,81 | 13,76 |
| DSpark n_max 3, p_min 0,25 (S=5 statt 19) | 13,02 | 12,71 |
| `LLAMA_EXPERT_PAGE_PREFETCH=8`, nur Decode | 13,01 | 13,24 |

| Qualitaet gegen Q4_K_M (`llama-perplexity`, 5 x 2048 Tokens Deutsch, Englisch, Code) | KLD Mittel | Median | gleicher Top-Token | PPL-Verhaeltnis |
|---|---|---|---|---|
| Mischdatei (Experten Q3_K, Rest Q4_K_M) | 0,095 | 0,010 | 91,3 % | 1,032 +- 0,010 |
| reines Q3_K_S | 0,129 | 0,014 | 89,9 % | 1,009 +- 0,011 |

- **Wohin die Tokenzeit geht.** Liegen alle Experten im RAM (derselbe Prompt wiederholt, Prompt-Cache an), schafft Q4_K_M 15,7-19 t/s statt ~8. gdb-Stichproben des Rechen-Threads in diesem Zustand: 49 % Warten auf die GPU, 49 % im kalten MoE-Knoten. Im Betrieb kommen also 60-75 ms SSD-Warten je Token dazu, mehr als die Haelfte. Die GPU-Fusionsknoepfe von Ling-tiny bringen bei flash nichts (18,0-20,9 gegen 17,2-20,0 t/s, andere Ausgabe-SHA) und bleiben draussen.
- **Mischdatei.** `tools/gguf_mix_experts.py` schreibt Metadaten und Tensoren der Basis in eine Datei und nimmt die 123 Tensoren `blk.*.ffn_{gate,up,down}_exps.weight` aus dem Spender. `download-ling-3-flash-q3.sh` laedt Q3_K_S (sha256 geprueft) und baut `~/models/ling-3-flash/Ling-3.0-flash-Q4_K_M-expq3k.gguf`. Ein Experten-Slice hat 2,4 statt 3,2-3,6 MiB, das Auto-Fit setzt S=19 statt 12. Die Mischdatei ist bei gleicher Groesse naeher am Original als reines Q3_K_S.
- **DSpark.** `inclusionAI/Ling-3.0-flash-dspark` (5 Layer, Block 8, Markov-Kopf) wird von `download-ling-3-flash-dspark.sh` ohne die eigenen Embeddings und den LM-Head konvertiert (600 MB Q8_0, beides kommt zur Laufzeit vom Zielmodell). `bailingmoe3.cpp` setzt dafuer `t_layer_inp`. Akzeptanz: n_max 8 63-70 % (mittlere Draft-Laenge 5,3-6), n_max 3 80-91 %. Ein Verify ueber k Tokens rechnet und liest aber die kalten Experten von k Tokens, geteilt wird nur der GPU-Teil: Q4_K_M kalt 6,84 / 7,36 gegen 7,62 / 7,57 t/s, Mischdatei siehe Tabelle. Nur wenn alles im RAM liegt, gewinnt er (n_max 3: 19 gegen 15,7 t/s, n_max 8: 13,5). Der Draft-KV braucht f16 2,56 GiB bei 32k Zellen, deshalb setzt der Launcher mit Draft ctx 8192. Offen: die Greedy-Ausgabe mit n_max 3 weicht von der ohne Draft ab (mit n_max 8 ueber 64 Tokens gleich); nicht untersucht, weil der Draft aus bleibt.
- **Kleinerer Drafter, kleinerer Draft-KV.** Nachmessung auf der Mischdatei, zwei verschachtelte Runden, n_max 3: ohne Draft 14,16 / 14,42 t/s; Q8_0-Drafter mit f16-KV (S=5) 12,47 / 13,01; Q4_K_M-Drafter (313 MiB, S=7) 13,20 / 13,12; Q8_0 mit q8_0-KV (S=8) 13,08 / 12,90; Q4_K_M mit q8_0-KV (S=10) 12,49 / 13,33. Akzeptanz ueberall 80-90 %. Der Drafter ist nicht der Engpass (5 ms je Schritt), das groessere Hot-Set schliesst die Luecke nicht. Die Q4_K_M-Datei ist wieder geloescht.
- **Draft-Laenge 2.** Gleiche Methode, Q8_0-Drafter: ohne Draft 13,72 / 14,32 t/s; n_max 2 mit f16-KV (S=5) 13,14 / 13,61; n_max 2 mit q8_0-KV (S=8) 13,42 / 13,28. Akzeptanz 90-95 %. Die Luecke schrumpft auf 4-7 %, bleibt aber ein Verlust.
- **Prefetch.** Neu `LLAMA_EXPERT_PAGE_PREFETCH_MAX_TOKENS` (Default und Obergrenze `LLAMA_EXPERT_TMAX`): der Prefetch laeuft nur bis zu dieser Batchgroesse. Auf Q4_K_M ohne Grenze 8,34 / 8,26 gegen 7,6-7,8 t/s bei 8 Vorhersagen (fehlende Slabs 7,2-7,6 statt 19,7 %), 5,34 t/s bei 16. Auf der Mischdatei mit Grenze 1 ein Verlust (Tabelle). Bleibt aus.

Einbau: `start-ling-3-flash.sh` mit `LING3_QUANT=expq3k|q4km` (Default expq3k), `LING3_DSPARK=0|1` und den beiden Prefetch-Knoepfen ausdruecklich. agollm: `config/llama/ling-3-flash.yaml` zeigt auf die Mischdatei (Routing 13 t/s, Prefill 30 t/s), README-Zeile und `config_test.go` angepasst; keine neuen Worker-Libs noetig. Die Q4_K_M-Splits bleiben als Rueckweg und Quelle der Mischdatei liegen, die Q3_K_S-Splits und die BF16-Zwischendatei des Drafts sind geloescht. Kontrolle ueber den Router: 220 Tokens mit 12,5 t/s bei agollm-Sampling.

Nicht gemessen: laengere Antworten als 192 Tokens je Prompt, Q3_K_M- oder Q2_K-Experten (Q2_K waere ~43 GiB), ein Paar-Kernel fuer Q3_K wie `ggml_vec_dot_q4_K_q8_K_pair` (die Mischdatei rechnet Gate und Up einzeln).

Messprogramme (gitignored): `benchmark-results/ling-dspark-20261114/` (`tools/arm.sh` kalter Decode-Arm, `tools/kld.sh`, `tools/cpusplit.py`, `tools/stacks.sh`, `runs/`, `kld/`).

# Offene Punkte der Kernel-Runde 2: Host zwischen den Tokens, Summen-Epilogue, Output-Quant vom 2026-11-13

**Ergebnis: Vier Aenderungen gegen den deployten Stand vom Vormittag, A/B/A/B: Ling-3.0-tiny Decode greedy 178,3 -> 181,7 t/s (+1,9 %), Tool-Anfragen 155,0 -> 158,1 t/s (+2,0 %), LFM2.5-1.2B 254,5 -> 258,4 (+1,55 %), FrogNano-4B 71,8 -> 72,3 (+0,75 %), MiMo unveraendert; alle Greedy-Ausgaben bitgleich. Dazu als Messung, nicht eingebaut: `output.weight` in Q4_K statt Q6_K bringt Ling-tiny weitere +4,8 % (184,8 -> 193,7 t/s) bei KLD 0,0036 gegen das bisherige Modell. Beides eingebaut (siehe Einbau).**

Wo die Zeit zwischen zwei Tokens bleibt (neuer Knopf `LLAMA_DECODE_TIMING=1`, druckt je 256 Ein-Token-Decodes die Hostzeit je Stufe nach stderr; dazu `tools/host_gap.py` auf dem nsys-Profil): Vor dem Start des Graphen liegen bei Ling ~0,28 ms Host. Davon waren ~45 us `llama_batch_allocr::init`, ~84 us zehn einzeln synchronisierte Eingabekopien des Schedulers, ~40 us die Kompatibilitaetspruefung des CUDA-Graphen; der Rest verteilt sich auf Server, Speicher-Update und `cudaGraphLaunch` (119 us Aufrufzeit, die GPU laeuft nach 16 us an). Der CPU-Sampler von nsys ueberzeichnet diese Posten um den Faktor 2-3 (Batch-Init 147 us im Profil, 45 us real); gezaehlt hat die A/B-Messung.

**Aenderungen:**
- `LLAMA_BATCH_SEQ_CPL_FAST` (`src/llama-batch.cpp`, Default 1, 0 = alter Pfad): Mit unified KV laeuft die Pruefung gekoppelter Sequenzen ueber `LLAMA_MAX_SEQ`^2 = 65536 Paare je Decode-Aufruf, auch wenn der Batch keine gekoppelte Sequenz enthaelt. Jetzt nur noch, wenn eine da ist. +0,8 % bei Ling.
- `GGML_CUDA_GRAPH_COMPAT_CACHE` (`ggml-cuda.cu`, Default 1): `ggml_cuda_graph_check_compability` lief je Token ueber alle 3000 Knoten; ein Graph mit unveraenderter uid behaelt sein Ergebnis. +0,3 %.
- `GGML_SCHED_ASYNC_USER_INPUTS=<Bytes>` (`ggml-backend.cpp` + `ggml-cuda.cu`, Default 0, Rezept 16384): Kleine Benutzereingaben eines Splits (Token, Positionen, Maske, ...) uebernimmt das CUDA-Backend in gepinnten Speicher und bringt sie mit einer Kopie und einem Kernel (`input_scatter`) auf dem Compute-Stream vor den Graphen, statt je Eingabe `cudaMemcpyAsync` + `cudaStreamSynchronize`. Der Aufrufer darf seinen Puffer sofort wiederverwenden. Syncs je Token 13 -> 6, Kopien 10 -> 4. +0,4 %. Nur asynchron einzeln kopieren brachte +0,27 %: jede kleine Kopie kostet auch auf dem Stream ~4 us.
- `GGML_CUDA_MMVQ_EPI_BIAS_SUM` (braucht `GGML_CUDA_MMVQ_EPI_BIAS`, Default 0): Der Shared-Expert-Down-Matvec addiert die acht gewichteten Experten-Zeilen selbst auf (gleiche Reihenfolge wie der fusionierte Add-Kernel), die Add-Kette entfaellt; `graph_optimize` zieht sie dafuer vor den Matvec. 23 von 23 Layern, 23 Starts weniger, aber nur +0,2 %: die acht zusaetzlichen Ladezugriffe je Zeile kosten den Matvec fast so viel wie der gesparte Kernel.

**Gemessen und verworfen:** Gate-Faktoren in `gated_delta_net` einmal je Block ueber Shared Memory statt je Warp: Kernel 10,3 -> 10,7 us, kein Gewinn (der Kernel haengt am State-Verkehr, nicht an den `expf`). `get_has_shift` (20 us im Profil, real unter 8 us): die Schleife ueber alle Zellen ist die Absicherung fuer KVFlash, bleibt.

**Output-Matvec:** `output.weight` ist bei Ling 12 % der Kernelzeit und bandbreitengebunden. Probe: nur diesen Tensor von Q6_K nach Q4_K umquantisiert (`llama-quantize --allow-requantize --tensor-type-file` mit verankerten Namen fuer alle 526 Tensoren, sonst aendert das Werkzeug weitere), Datei `~/models/ling-3.0-tiny/Ling-3.0-tiny-Q4_K_M-outq4k.gguf` (-59 MiB). Decode 184,8 -> 193,7 t/s (+4,8 %). Gegen das heutige Modell (`llama-perplexity`, 3 x 4096 Tokens `long.txt`): KLD 0,0036, gleicher Top-Token 96,4 %, PPL-Verhaeltnis 1,0034 +- 0,0012. Zum Vergleich: der MLA-Decode-Kernel lag bei KLD 0,0052, der Unterschied zwischen Decode- und Prefill-Pfad bei 0,011. Die Probe quantisiert einen schon quantisierten Tensor; aus dem Original waere es etwas besser. Bei FrogNano (27 % der Kernelzeit) und MiMo waere der Hebel groesser.

**Weiter offen:** KDA-Ausgang (Norm + Gate + q8_1 in einem Kernel, 18 Starts) und MLA-Layer (Gate-Kette, zwei Concats, ~30 Starts) - nach der Erfahrung mit den Epilogues je etwa ein Drittel der Rechnung aus den Startzahlen, zusammen unter 1 %. Server-Anteil zwischen den Tokens ~70 us, nicht aufgeschluesselt (`tools/server/server-context.cpp` traegt uncommittete Aenderungen einer anderen Session).

Tests: `test-backend-ops -b CUDA0` neu `MUL_MAT_BIAS_SUM` (8, Faltung greift 8 von 8); mit allen Knoepfen an und aus MUL_MAT 1177, MUL_MAT_VEC_FUSION 446, ADD, RMS_NORM, GATED_DELTA_NET, KDA_DECODE_LAYER, MUL_MAT_ID_WEIGHTED: alle OK. Laeufe in `benchmark-results/cuda-kernels-20261113/runs/`: `h-cpu` (CPU-Samples), `ht-*` (Decode-Timing), `h1*`/`h4*`/`sum`/`smem` (Einzelmessungen), `r3-*` (Gesamt), `o3-*` (andere Modelle), `oq-*` und `outq4k/` (Output-Quant), `dm3-*`/`dep3-*`/`sage3-*` (Nachkontrolle des Deploys). Die Typliste der Umquantisierung liegt in `tools/ling-tiny-outq4k-tensor-types.txt`.

## Einbau (2026-11-13, Runde 3)

Die vier Knoepfe (`GGML_SCHED_ASYNC_USER_INPUTS=16384`, `GGML_CUDA_MMVQ_EPI_BIAS_SUM=1`, dazu die beiden Default-1-Knoepfe ausdruecklich) stehen in den agollm-Rezepten `ling-tiny` und `lfm2.5-1.2b` (`config_test.go` prueft sie fuer ling-tiny) sowie in `start-ling-tiny.sh` und `start-lfm25-1.2b.sh`. Ling-tiny laedt in Rezept und Launcher jetzt `Ling-3.0-tiny-Q4_K_M-outq4k.gguf`; die bisherige Datei bleibt daneben liegen. Deployt nach agollm `workers/llama`: `libggml-base.so.0`, `libggml-cuda.so.0` und `libllama.so.0` aus `build-main-sm75` (ORIGIN `host-gap=20261113T160513Z`, Backup `runtime/llama-build-before-host-gap-20261113T160513Z`); die uncommitteten Aenderungen anderer Sessions in diesen Libs (`src/` vom 2026-11-02, `fattn*` vom 2026-11-06/10) sind aelter als die letzten Deploys, die Quellen von `libggml-base` waren seit 774bf9654 unveraendert. Nachkontrolle mit dem Worker-Verzeichnis und den Rezepten, ohne Fehler: Ling-tiny 193,6 t/s greedy (neue SHAs wegen der Modelldatei, in zwei Laeufen und gegen `build-main-sm75` gleich), nach 8,2k Prompt 179,8 t/s bei 1791 t/s Prefill; LFM2.5 258,8, FrogNano 72,8, MiMo 41,6 t/s und Sage (A/B alte gegen neue Libs 36,6 / 35,9 t/s, Rauschen) mit denselben SHAs wie zuvor. Live-Worker (agollm-Sampling, Chat): 191,2 / 191,2 t/s Decode (vorher 178,2 / 178,4).

# CUDA-Kernel Runde 2: Matvec-Epilogues, Norm-Zeile, GDN-Gates vom 2026-11-13

**Ergebnis: Elf weitere Knoepfe, die Kleinkernel in die Kernel davor oder dahinter falten. Ling-3.0-tiny gegen den deployten Stand (`build-main-sm75`), A/B/A/B: Decode greedy 164,2 -> 180,3 t/s (+9,8 %), Tool-Anfragen mit agollm-Sampling 142,7 -> 154,9 t/s (+8,6 %), Decode nach 8,2k Prompt 154,0 -> 167,1 t/s (+8,5 %), Prefill unveraendert. Alle Greedy-Ausgaben bitgleich (SHA), auch ueber 2 x 1500 Tokens. Kernelstarts je Token 934 -> 593, dazu 36 Kopierknoten weniger. LFM2.5-1.2B +1,1 %, FrogNano, MiMo, Sage und Qwen3.6 unveraendert (gleiche SHA). Alle Knoepfe Default 0; eingebaut in Ling-tiny und LFM2.5 (siehe Einbau).**

Ausgangslage (nsys mit den Knoepfen der MNN-Runde, `runs/p-ling-dec`): 934 Kernel je Token, 5,54 ms Kernelzeit, dazu 0,39 ms Luecken zwischen den Kerneln und 0,63 ms Host zwischen den Tokens. 70 % der Starts laufen kuerzer als 5 us (27 % der Kernelzeit). Die grossen Matvecs sind bandbreitengebunden: Experten Gate/Up 226 GB/s, Q8_0 k/v 235 GB/s, `output.weight` (198 MB je Token, 12 % der Kernelzeit) am Limit. Bei FrogNano (27 % der Kernelzeit im Output-Matvec, 521 MB) und MiMo (834 MB) gilt das fuer fast alles; dort hilft kein Kernel mehr, nur weniger Bytes. Ein Kernelstart kostet auf der 1660 Ti 1,4-3,3 us plus 0,2-0,45 us Luecke, ein Matvec traegt 2-3 us Fixkosten. Der Hebel bei Ling ist also weiter die Zahl der Starts.

**Knoepfe** (alle `ggml/src/ggml-cuda/`, Default 0, geplant in `ggml_cuda_graph_fusion_plan`):
- `GGML_CUDA_GDN_GATE_FUSION`: `gated_delta_net` rechnet die Gate-Kette `scale(sigmoid(mul(x, a)))` und das Sigmoid von beta selbst. Dazu zieht `graph_optimize` die Einzelnutzer-Ketten vor ihren GDN-Knoten, damit ihre Eingaben bis dahin belegt bleiben; State- und L2-Faltung treffen damit 18 von 18 Layern (vorher 17 und 16).
- `GGML_CUDA_MMVQ_EPI_CONV` (braucht `GGML_CUDA_CONV_CONCAT_FUSION`): der Matvec der q/k/v-Projektion wendet die kausale Conv samt SiLU auf jede fertige Zeile an und schreibt den neuen Conv-State; Concat, Conv, SiLU und Kopie entfallen (54 je Token). `GGML_CUDA_CONV_STATE_INPLACE` liest den Conv-State dabei direkt aus der Cache-Zeile (`get_rows` entfaellt).
- `GGML_CUDA_MMVQ_EPI_GATE`: `mul_mat -> sigmoid -> mul(., other)` (Ausgangs-Gate der KDA-Layer) im Matvec.
- `GGML_CUDA_MMVQ_EPI_WEIGHT`: `mul_mat_id -> mul(., Gewicht je Experte)` (MoE-Down) im Matvec.
- `GGML_CUDA_MMVQ_EPI_BIAS`: Matvec mit Bias allein nimmt den einfachen Kernel mit Add-Epilogue statt des Gate/Bias-Kernels (0,45-0,77 us schneller je Aufruf).
- `GGML_CUDA_MMVQ_INPUT_ALIAS` (gab es schon, Default 0): Gate/Up/SiLU des Shared Expert darf seinen Eingang ueberschreiben, damit greift die GLU-Fusion in allen 23 MoE-Layern.
- `GGML_CUDA_Q8_1_REUSE_SLOTS` (1..8, Default 1): mehrere q8_1-Kopien statt einer; mit 4 brauchen noch 48 % der Matvecs eine eigene Quantisierung (vorher 64 %).
- `GGML_CUDA_NORM_Q8_1` (braucht `GGML_CUDA_Q8_1_REUSE`): `rms_norm * weight` einer Zeile schreibt die q8_1-Kopie gleich mit (`rms_norm_row_f32`).
- `GGML_CUDA_NORM_ADD_FUSION`: derselbe Kernel uebernimmt das Residual-Add vor der Norm.
- `GGML_CUDA_CONT_FUSION`: `cont` eines schon zusammenhaengenden Ergebnisses entfaellt (Matvec schreibt direkt in die Kopie, die Norm hinter `gated_delta_net` liest dessen Ausgabe).

Ein KDA-Layer braucht damit 11 statt 21-23 Kernel und keinen Kopierknoten mehr, ein MoE-Layer 10 statt 17.

Grenzbeitraege im Paket (Ling greedy ohne Spekulation, "ohne X" gegen das Mittel der beiden Nachbarlaeufe mit allen):

| ohne | t/s | Beitrag |
|---|---|---|
| GDN-Gates | 176,8 | 1,5 % |
| Conv-Epilogue | 176,4 | 1,5 % |
| Input-Alias | 176,8 | 1,3 % |
| q8_1-Slots | 177,0 | 1,2 % |
| Norm-q8_1 | 177,4 | 1,1 % |
| Norm-Add | 177,7 | 0,8 % |
| Gate-Epilogue | 177,7 | 0,8 % |
| Bias-Epilogue | 177,9 | 0,7 % |
| Gewichts-Epilogue | 178,1 | 0,65 % |
| Cont | 178,3 | 0,5 % |
| Conv-State in place | 178,3 | 0,4 % |

Andere Modelle mit allen Knoepfen (gleiche SHA, Fehler 0): LFM2.5-1.2B 248,2 -> 251,0 t/s (+1,1 %), MiMo-9B 40,99 -> 41,13 (A/B/A/B, +0,3 %), FrogNano-4B 72,4 -> 72,2 (Rauschen), Sage und Qwen3.6-hybrid gleiche SHA bei verrauschter Zeit.

Fallstricke unterwegs:
- Die Lib baut mit `-use_fast_math`. Schon das Vorziehen von `expf(g)` in ein lokales Array aenderte die FMA-Kontraktion im GDN-Update und damit die Ausgabe. Gefaltete Schritte stehen deshalb in derselben Ausdrucksform wie der Kernel, den sie ersetzen; geprueft wird per SHA gegen den alten Build mit Knopf aus und an.
- Der Gate/Bias-Kernel (`has_fusion`) ist als reiner Matvec 50-100 % langsamer (Q6_K-Experten 21,9 -> 39 us). Epilogues haengen deshalb am einfachen Kernel, und zwar als eigene Variante je Art: Code einer anderen Art im selben Kernel bremst das Skalarprodukt, auch wenn er nie laeuft (21,9 -> 26,2 us). Ein indiziertes lokales Array im Epilogue machte alle Fusionskernel 3-5-mal langsamer (Stack fuer jeden Thread).
- Epilogue-Eingaben nach der Reduktion zu laden kostet 2-6 us; sie werden vor dem Skalarprodukt geladen.
- Speicherplan: uebersprungene Knoten zaehlen in den Bereichspruefungen nicht als Schreiber. Die Kopie hinter `gated_delta_net` legt der Allokator auf dessen eben frei gewordene Eingaben; dort liest stattdessen die Norm die GDN-Ausgabe. Das Add vor der Norm wird nur gefaltet, wenn es nicht schon mit dem Matvec davor lief (`ran_idx`).
- Die Umordnung der GDN-Eingaben riss zuerst Conv und SiLU von v auseinander (18 Kernel mehr); v bleibt jetzt stehen.

Geprueft und verworfen: unabhaengige Kernel im CUDA-Graph parallel legen (`tools/graphpar.cu`, `tools/graphdag.cu`). Kleinstkernel kosten parallel 0,6 statt 1,0 us, ein Zweier-Diamant wird langsamer, ein KDA-artiger Layer gewinnt 8,4 von 96,6 us. Das waeren bei Ling etwa 4 % bei hohem Risiko (jede Speicherwiederverwendung wird zur Abhaengigkeit).

**Offen** (aus `runs/p-ling-final`: 593 Kernel, 5,11 ms Kernelzeit, 52 % der Starts unter 5 us):
- 90 `quantize_q8_1` hinter Matvecs (Experten- und Shared-Aktivierungen, GDN-Ausgang): ~2,5 %; die Zeilen eines Matvecs entstehen in verschiedenen Bloecken, also nur mit eigenem Kernel fuer Gate/Up + Quantisierung.
- MLA-Layer (6 x ~25 Kernel): Norm-Zeile fuer 256 Spalten, Gate-Kette, zwei Concats; ~1,5 %.
- Host zwischen den Tokens 0,65 ms (10 %).
- `gated_delta_net` rechnet die Gates in jedem Warp (+0,7 us je Layer); einmal je Block ueber Shared Memory.
- `rms_norm_row_f32` braucht 3,7 us (ein Block mit 1024 Threads); ein schlankerer Block aendert die Summenreihenfolge und damit die Ausgabe.
- Planzeit 0,38 ms mit allen Knoepfen; faellt mit CUDA-Graphen nur beim Capture an.
- Output-Matvec: bandbreitengebunden; nur mit kleinerem Quant fuer `output.weight` (Q4_K: -31 % Bytes, ~3 % bei Ling, ~8 % bei FrogNano) oder einer Vorauswahl der Kandidaten, beides aendert die Ausgabe.

Tests: `test-backend-ops -b CUDA0` neu `KDA_DECODE_LAYER` (8: ein Decode-Token durch einen KDA-Layer wie im Modellgraph, vier Quant-Typen, Cache-Inhalt im Ergebnis; mit Knoepfen greifen alle Faltungen) und `MUL_MAT_ID_WEIGHTED` (8). Mit allen Knoepfen an und aus: MUL_MAT 1177, MUL_MAT_ID 863, MUL_MAT_VEC_FUSION 446, RMS_NORM, RMS_NORM_MUL_ADD, SSM_CONV*, GATED_DELTA_NET*, L2_NORM, CONCAT, GET_ROWS, CPY, CONT, ADD, MUL, SCALE: alle OK.

Laeufe: `benchmark-results/cuda-kernels-20261113/runs/` (`p-*`: nsys-Profile, `ab-*`: A/B/A/B gegen `build-main-sm75`, `loo-*`: Grenzbeitraege, `om-*`/`om2-*`/`lf-*`/`mi-*`: andere Modelle, `dep-*`: Nachkontrolle des Deploys). Werkzeuge: `tools/ab.sh`, `tools/profile.sh`, `tools/knobs.sh`, `tools/decode_shapes.py`, `tools/decode_seq.py`, `tools/diff_counts.py`. Build `build-mnn-sm75`.

## Einbau (2026-11-13, Runde 2)

Die elf Knoepfe (`GGML_CUDA_Q8_1_REUSE_SLOTS` auf 4, die uebrigen auf 1) stehen in den agollm-Rezepten `ling-tiny` und `lfm2.5-1.2b` (`config_test.go` prueft sie fuer ling-tiny) sowie in `start-ling-tiny.sh` und `start-lfm25-1.2b.sh`. FrogNano, MiMo, Sage, Qwen3.6, Clover und Holo4 bleiben ohne (kein messbarer Effekt). Deployt nach agollm `workers/llama`: nur `libggml-cuda.so.0` aus `build-main-sm75` (ORIGIN `cuda-kernels2=20261113T143420Z`, Backup `runtime/llama-build-before-cuda-kernels2-20261113T143420Z`); die uncommitteten Aenderungen anderer Sessions in der Lib (`fattn*`, vom 2026-11-06/10) sind aelter als die letzten Deploys und damit unveraendert, die Quellen von `libggml-base` ebenso. Nachkontrolle mit dem Worker-Verzeichnis und den Rezepten, jeweils gleiche SHA wie mit der alten Lib und ohne Fehler: Ling-tiny 180,3 t/s, LFM2.5 254,0, FrogNano 71,7, MiMo 41,4, Sage 35,3 t/s. Live-Worker (agollm-Sampling, Chat): 178,2 / 178,4 t/s Decode (vorher 161,7 / 162,8).

# MNN-Ideen fuer den CUDA-Pfad: Linear-Attention-Fusion und q8_1-Wiederverwendung vom 2026-11-13

**Ergebnis: Vier neue Fusionen aus der Analyse von alibaba/MNN (dort rechnet ein GDN-Layer im Decode mit zwei Kerneln). Ling-3.0-tiny gegen die deployten Libs aus `workers/llama`, A/B/A/B: Decode greedy 152,1 -> 165,0 t/s (+8,5 %), Tool-Anfragen mit agollm-Sampling 139,2 -> 150,2 t/s (+7,9 %), Decode nach 8,2k Prompt 136,2 -> 145,9 t/s (+7,1 %), Prefill unveraendert. Alle Greedy-Ausgaben bitgleich (SHA). FrogNano-4B und LFM2.5-1.2B +1,1 %, MiMo-9B +0,8 %, Sage und Qwen3.6-35B-A3B im Rauschen. Alle Knoepfe Default 0; eingebaut in Ling-tiny, FrogNano, LFM2.5 und MiMo (siehe Einbau).**

Ausgangslage (nsys `benchmark-results/gpu-kernels-20261109/runs/lt-nsys`): ein KDA-Layer von Ling-tiny kostet im Decode 138,8 us Kernelzeit, davon 78 us Matvecs und ~19 Kleinkernel um den eigentlichen `gated_delta_net`: drei Concats (Conv-State + neue Spalte), drei Conv-State-Kopien, drei `ssm_conv`, zwei `l2_norm`, Gate-Kette, `get_rows` des 1-MiB-States aus `build_rs` und fuenf `quantize_q8_1` auf demselben `cur`. MNN (`source/backend/cuda/execution/LinearAttentionExecution.cu`) faltet Conv, SiLU und State-Update in einen Kernel und L2-Norm sowie Gate in den Rekurrenzkernel. Die MNN-Kernel selbst sind schwaecher als unsere (State im globalen Speicher, keine CUDA-Graphs); uebernommen sind nur die Fusionsgrenzen.

**Knoepfe** (alle `ggml/src/ggml-cuda/`, Default 0):
- `GGML_CUDA_CONV_CONCAT_FUSION`: `concat(conv_state, x)` -> `ssm_conv` (+ Bias/SiLU) plus die Kopie(n) des neuen Conv-State-Fensters in den Cache laufen als ein Kernel (`ssm-conv.cu` `ssm_conv_concat_f32`, bis 32 Tokens, bis 8 Rollback-Kopien). Dazu zieht `ggml_backend_cuda_graph_optimize` jede `ssm_conv` direkt hinter Concat und Kopien (vor der Speicherplanung), sonst vergibt der Allokator den Speicher der Concat-Quellen neu, bevor die Conv sie liest. Ling: 54 von 54 Concats. Bei qwen35 greift es nicht (der gesammelte Conv-State hat dort nur einen Verbraucher, die SiLU-Ausgabe landet in seinem Speicher; das waere ein echter Race), LFM2: 9 Layer.
- `GGML_CUDA_GDN_STATE_INPLACE`: `get_rows(states, s_copy)` einer Sequenz -> `gated_delta_net` liest die Cache-Zeile direkt (`state_ids` im Kernel), die 1-MiB-Kopie pro Layer entfaellt.
- `GGML_CUDA_GDN_L2_FUSION`: `l2_norm(q)`, `l2_norm(k)` im GDN-Kernel, gleiche Reduktionsreihenfolge wie `l2_norm_f32` (deshalb bitgleich); nur bis 32 Tokens, im sequenziellen Prefill-Loop waeren die Reduktionen teurer als die separaten Kernel.
- `GGML_CUDA_Q8_1_REUSE`: `ggml_cuda_mul_mat_vec_q` quantisiert in einen festen 1-MiB-Puffer des Kontexts und nutzt ihn fuer folgende Matvecs auf denselben Daten, bis ein Knoten den Quellbereich beschreibt. Ling: 36 % der Matvec-Aufrufe ohne eigene Quantisierung.
- `GGML_CUDA_GRAPH_FUSION_TRACE=1`: Planstatistik und q8_1-Trefferquote auf stderr. `GGML_CUDA_GRAPH_OPT_MAX_FANOUT` (Default 3): Fan-out-Grenze des Upstream-Concurrency-Passes.

Mechanik: `graph-fusion.cuh` + `ggml_cuda_graph_fusion_plan` (ggml-cuda.cu) planen vor jeder Graph-Auswertung, welche frueheren Knoten uebersprungen werden. Bedingungen: alle Verwendungen im selben Split (globale Use-Counts), kein Knoten zwischen Quelle und uebernehmendem Kernel beschreibt die Quellen, und auch die Ausgabe des uebernehmenden Kernels selbst ueberlappt keine Quelle (Conv-Ausgabe darf `x` nur elementgleich ueberdecken; der Kernel liest dafuer erst alle Eingaben seiner Zeile). Planzeit 0,11 ms; mit CUDA-Graphen faellt sie nur beim Capture an, bei MiMo (Graphen wegen veraenderlicher Expertengewichte aus) jeden Token.

Grenzbeitraege im Paket (Ling greedy, "ohne X" gegen Mittel der beiden benachbarten Laeufe mit allen vier):

| ohne | t/s | Beitrag |
|---|---|---|
| Conv-Concat-Fusion | 157,96 | 3,7 % |
| q8_1-Reuse | 160,74 | 2,6 % |
| State in place | 159,80 | 2,4 % |
| L2-Fusion | 161,96 | 0,9 % |

Andere Modelle (A/B/A/B, Greedy-SHA gleich, Fehler 0):

| Modell | Basis | alle vier |
|---|---|---|
| FrogNano-4B (qwen35, MTP) | 68,7 | 69,5 (+1,1 %) |
| LFM2.5-1.2B (lfm2) | 245,5 | 248,1 (+1,1 %) |
| MiMo-V2.6-9B (qwen35, ohne CUDA-Graphen) | 41,3 | 41,7 (+0,8 %) |
| Qwen3.6-35B-A3B hybrid (DFlash, Drafts gleich) | 48,9 | 48,7 (Rauschen) |
| Sage-A1.5 (qwen35moe) | 37,1 | 38,1 (Rauschen, +-5 %) |

Fallstricke unterwegs: (1) Der erste Stand stuerzte im letzten KDA-Layer mit einem illegalen Speicherzugriff ab: die `ids` des uebersprungenen `get_rows` sind fuer den Allokator danach tot, ihr Speicher war vor dem GDN schon neu vergeben (`id=1081396167`). Jetzt wird auch der Bereich der Indizes bis einschliesslich des GDN geprueft. (2) Ohne die Umordnung griff die Concat-Fusion nur 16 von 54 Mal, aus demselben Grund. (3) Die erste Planversion (Verbraucher-Map ueber alle Knoten, 0,5 ms) kostete MiMo ohne CUDA-Graphen 4 %; jetzt Vorwaertssuche ab dem Kandidaten bis zur Use-Count-Zahl.

Nicht umgesetzt / ohne Gewinn: `GGML_CUDA_GRAPH_OPT=1` startet auf Ling keine Streams (der Pass sucht nur `attn_norm` mit Q/K/V-Join; KDA hat 6 Zweige, MLA 2), auf FrogNano 68,5 gegen 68,7 t/s. Stream-K pro Quant-Typ: Q8_0 ist bei Ling 2 %, MiMo 1 %, FrogNano 36 % der Gewichte, hoechstens ~1 % Prefill. Generische Elementketten-Fusion (Gate-Kette): ~1 %, konkurriert mit der Top-k-MoE-Fusion, die am Sigmoid beginnt. Int4-GEMV mit Gleitkomma-Aktivierungen (MNN `GEMV_FpAInt4B_V14`): neuer Pfad fuer alle K-Quants, der Reuse holt den Grossteil billiger.

Tests: `test-backend-ops -b CUDA0` neu `SSM_CONV_CONCAT_STATE` (14, inkl. 2 Sequenzen, 3 Rollback-Kopien, n_t 1/4/32/33) und `GATED_DELTA_NET_STATE_ROWS` (16, inkl. Lesen und Schreiben derselben Cache-Zeile), beide als ganzer Graph; dazu SSM_CONV, SSM_CONV_BIAS_SILU, GATED_DELTA_NET, L2_NORM, CONCAT, GET_ROWS, CPY, MUL_MAT, MUL_MAT_ID, MUL_MAT_VEC_FUSION mit allen Knoepfen an und aus: alle OK.

Laeufe: `benchmark-results/mnn-ideas-20261113/runs/` (`ab-*`, `loo-*`: Ling greedy; `tools-*`, `pp-*`: Tools und 8,2k-Prefill; `dep-*`/`new-*`: deployte Libs gegen neuen Build; `mm-*`: andere Modelle; `go-*`: GRAPH_OPT). Build `build-mnn-sm75` (gleiche CMake-Optionen wie `build-main-sm75`). Werkzeuge: `tools/arm.sh`, `tools/mbench.py`.

## Einbau (2026-11-13)

Die vier Knoepfe stehen auf 1 in den agollm-Rezepten `ling-tiny`, `frognano-4b-2609`, `lfm2.5-1.2b` und `mimo-v2.6-9b` (`config_test.go` prueft sie fuer ling-tiny) sowie in `start-ling-tiny.sh`, `start-frognano-4b.sh` und `start-lfm25-1.2b.sh`. Sage, Qwen3.6, Clover und Holo4 bleiben ohne (kein messbarer Effekt). Deployt nach agollm `workers/llama`: nur `libggml-cuda.so.0` aus `build-main-sm75` (ORIGIN `mnn-fusion=20261113T102111Z`, Backup `runtime/llama-build-before-mnn-fusion-20261113T102111Z`); die uncommitteten Aenderungen anderer Sessions in der Lib sind aelter als das Deploy vom 2026-11-10 und damit unveraendert, `libggml-base` ist seit 774bf9654 unveraendert. Nachkontrolle mit dem Worker-Verzeichnis: Ling-tiny 166,2 t/s greedy, gleiche SHAs; FrogNano 70,3, LFM2.5 247,6, MiMo 39,8 t/s, jeweils gleiche SHA wie in den Messlaeufen. Live-Worker (agollm-Sampling, Chat): 161,7 / 162,8 t/s Decode.

# GPU-Auslastung Ling-3.0-tiny: MLA-Prefill entpackt, Reasoning-Budget, top-k und get_rows vom 2026-11-10

**Ergebnis: Vier Aenderungen, A/B/A/B gegen die deployten Binaries (Rezept `ling-tiny`, Sampling wie agollm: temp 1,0 / top_k 20 / top_p 0,95, Anfragen mit Tools): Prefill +21 % bei ~4k Tokens (1420 -> 1724 t/s) und +46 % bei ~9,5k (1191 -> 1742 t/s), Decode +11 % (130,6 -> 145,2 t/s). Groesster Hebel fuer pps ist die MLA-Attention im Prefill, fuer tps im Betrieb ein CPU-Durchlauf ueber das ganze Vokabular je Token im Reasoning-Budget-Sampler.**

| Ausgangslage (nsys, deployte Libs) | |
|---|---|
| Prefill 9,5k: Tile-Attention D=576 (6 MLA-Layer) | 45 % der Kernelzeit (3,4 von 7,4 s), 2,9 TFLOPS |
| Prefill 9,5k: MMQ / `gated_delta_net` | 34 % / 8 % |
| agollm-Betrieb (Journal): 4k neue Tokens auf 6-10k Kontext | ~950 t/s Prefill |
| Decode kurz: Kernelzeit / Wall | 6,17 / 6,76 ms je Token, 1192 Kernel, 74 % kuerzer als 5 us |
| Decode mit Tools (Grammar -> CPU-Sampling) gegen ohne | 133,4 gegen 147,3 t/s |

**Aenderungen:**
- **MLA-Prefill als Multi-Head-Attention** (`src/llama-graph.cpp` `build_attn_mla_mha`, eingebunden in `src/models/bailingmoe3.cpp`; Knopf `LLAMA_MLA_MHA_MIN_TOKENS`, Default 0 = absorbiert wie bisher, Rezept 128): Ab dieser Ubatch-Groesse werden die latenten Cache-Zeilen mit `wk_b`/`wv_b` je Kopf entpackt (K 192, V 128, 16 KV-Koepfe) statt `wk_b` in Q zu absorbieren (576/512 auf einem KV-Kopf). Das sind 640 statt 2176 FLOPs je Paar und Kopf; das Entpacken kostet je KV-Zeile 4,2 MFLOP, verteilt auf 2048 Query-Tokens. Der Tile-Kernel bekommt dafuer eine 192/128-Instanz ohne GQA-Packung (`fattn-tile.cuh`, Auswahl in `fattn.cu`). Op (KV 8192, 2048 Tokens): 204 -> 53 ms. Ende-zu-Ende (nur dieser Knopf, A/B/A/B): ~2k Tokens 1645 -> 1842 t/s (+12 %), ~4k 1496 -> 1812 (+21 %), ~9,5k 1217 -> 1758 (+44 %); Decode unveraendert. KLD gegen den Decode-Pfad 0,0113 (heutiger Prefill-Pfad 0,0111), PPL-Verhaeltnis 1,000. VRAM-Spitze 5132 -> 5082 MiB (die Zwischenpuffer der 16x512-Attention fallen weg). Greift nur fuer `wk_b`-Typen, die das Backend nach F32 casten kann (F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1).
- **Reasoning-Budget** (`common/reasoning-budget.cpp`; `LLAMA_REASONING_EOG_MASK_FAST`, Default 1, 0 = alter Pfad): Die Fork-Sperre fuer EOG-Tokens waehrend des Denkens rief fuer jeden der 157k Kandidaten `llama_vocab_is_eog` (Set-Lookup) auf, ~0,7 ms je Token auf dem Host, waehrend die GPU wartet. Betroffen ist jede Anfrage mit CPU-Sampling, also alle Tool-Anfragen von agollm (Grammar schaltet das Backend-Sampling ab). Jetzt werden die EOG-IDs einmal je Anfrage gesammelt und direkt gesperrt. Tools: 134,1 -> 147,4 t/s (+9,9 %); Chat mit CPU-Sampling 133,5 -> 147,1 (+10 %), Ausgabe identisch (4/4 Laeufe).
- **top-k ueber das Vokabular** (`ggml-cuda/top-k.cu`; `GGML_CUDA_TOP_K_LARGE`, Default 4096 Spalten, 0 = aus): CUDA 12.0 hat kein `DeviceTopK`, top-k lief als kompletter Radix-Sort (4 Durchlaeufe ueber 157k). Neu: zwei Stufen (je Warp die k besten, Merge je Block, Merge ueber die Bloecke) fuer k <= 32. k=1: 158 -> 7,9 us, k=20: 155 -> 67 us. Backend-Sampling: greedy 147,2 -> 150,3 t/s (+2,1 %), top_k 20 147,2 -> 148,6 (+1,0 %), Ausgabe identisch.
- **get_rows mit schmalen Zeilen** (`ggml-cuda/getrows.cu`; `GGML_CUDA_GET_ROWS_NARROW`, Default 8 Elemente, 0 = aus): Der Backend-top-p-Sampler sortiert die Logits per `get_rows` auf [1, 157184]; der Kernel startete dafuer 157184 Bloecke mit je einem Element (2,0 ms je Token). Jetzt ein Thread je Element: 14 us. Trifft Clients mit `top_k=0`: 102,0 -> 129,3 t/s (+27 %).

Gesamtvergleich (A/B/A/B, alte Libs aus `workers/llama` gegen neuen Build mit `LLAMA_MLA_MHA_MIN_TOKENS=128`, Tool-Anfragen):

| | alt | neu |
|---|---|---|
| Decode kurz (go, code; 256 Tokens) | 130,6 t/s | 145,2 t/s (+11,2 %) |
| Prefill ~4k Tokens | 1420 t/s | 1724 t/s (+21,4 %) |
| Prefill ~9,5k Tokens | 1191 t/s | 1742 t/s (+46,3 %) |
| Decode nach ~4k / ~9,5k Prompt | 124,9 / 123,9 t/s | 133,5 / 137,2 t/s |

Verworfen: Prefill-Ubatch 4096 statt 2048 (~4k: -5 %, 9,5k: +-0). F16-cuBLAS statt MMQ: auf der 1660 Ti 1,85 TFLOPS gegen 9,1 TOPS (MMQ dp4a, Q4_K, 4096x14336, 512 Spalten); die MoE-Matmuls im Prefill laufen schon mit ~8,6 TOPS.

**Offene Hebel** (geschaetzt aus den Profilen, nicht umgesetzt):
- Host zwischen den Tokens, ~0,45 ms (~7 %): 9 synchrone Eingabe-Uploads (je ~17 us), 6 ueberfluessige Stream-Syncs, `llama_batch_allocr::init` ~0,1 ms; im CPU-Sampling-Pfad zusaetzlich `set_logits` (157k Kandidaten, ~0,2 ms) und der top-k-Partial-Sort (~0,1 ms).
- Kleine Matvecs: Shared Expert, MLA-Projektionen, Router (F32), `attn_output` (Q5_K) laufen mit 90-180 GB/s; zur Bandbreitengrenze fehlen ~1 ms je Token, realistisch 0,3-0,5 ms (5-7 %).
- `quantize_q8_1`: 268 Aufrufe je Token (0,47 ms), etwa die Haelfte quantisiert eine schon quantisierte Eingabe noch einmal (q/k/v/f/g der KDA-Layer): ~3 %.
- Kurze Elementkernel (~1,2 ms je Token): Fusion 2-4 %.
- Prefill: `gated_delta_net` rechnet sequenziell (3,4 us je Token und Layer, nach der MLA-Aenderung 12 % bei 9,5k), ein Chunk-Kernel spart geschaetzt ~7 %. Der 192/128-Tile-Kernel liegt bei 3,2 TFLOPS (30 % FP16). Das Entpacken von `wk_b` laeuft als F32-SGEMM (128 ms bei 9,5k).
- Tool-Anfragen sind auch mit greedy und gleicher Binary nicht reproduzierbar (Chat ohne Tools schon); Ursache offen.

Laeufe: `benchmark-results/gpu-util-20261110/runs/` (`u-*-nsys`: Profile, `p-*`/`pab-*`: MLA-Prefill, `e-*`/`e4-*`: Reasoning-Budget, `tk*`: top-k, `gr-*`: get_rows, `f-*`: Gesamtvergleich, `s-*`: Sampling-Modi). Werkzeuge: `tools/mbench.py` (neu: `--samp`, `--tools`, `--chat`), `tools/prefill_kernels.py`. Tests: `test-backend-ops -b CUDA0` FLASH_ATTN_EXT alle Faelle OK (192/128 jetzt auch ohne GQA), TOP_K 457/457 (neu: 157184 Spalten), GET_ROWS (auch mit `GGML_CUDA_GET_ROWS_NARROW=64`).

## Einbau und andere Modelle (2026-11-10, Nachmittag)

**Eingebaut:** `ling-tiny.yaml` und `start-ling-tiny.sh` setzen alle vier Knoepfe (`LLAMA_MLA_MHA_MIN_TOKENS=128`, die drei uebrigen mit ihren Defaults), `config_test.go` prueft die beiden wichtigen. Deployt nach agollm `workers/llama`: `libggml-cuda.so.0`, `libllama.so.0`, `libllama-common.so.0` aus `build-main-sm75` (ORIGIN `gpu-util=20261110T122939Z`, Backup `runtime/llama-build-before-gpu-util-20261110T122939Z`). Die uncommitteten Aenderungen anderer Sessions in diesen Libs sind aelter als der Deploy vom 2026-11-09 und damit unveraendert; `libllama-common` ist seit dem 2026-11-02 nur um `reasoning-budget.cpp` gewachsen. Im laufenden Worker: 4747 Tokens Prefill mit 1745 t/s, Decode mit Tools 141,7 t/s.

**Andere Modelle** (A/B/A/B auf dem neuen Build, Ausgabe-SHA in allen Faellen gleich):

| Aenderung | betrifft | gemessen |
|---|---|---|
| EOG-Maske im Reasoning-Budget | jede Anfrage mit CPU-Sampling und offenem Denkblock: Tools (Grammar) oder Rezepte ohne Backend-Sampling; Kosten wachsen mit dem Vokabular (Qwen3.5-Familie 248k, Gemma4 262k) | Sage-A1.5 Tools 34,8 -> 38,2 t/s (+9,8 %), FrogNano-4B Chat 63,2 -> 68,9 (+9,1 %), MiMo-9B Tools 39,3 -> 40,2 (+2,2 %), Mage-VL Chat +-0 (Budget dort nicht aktiv) |
| MLA-Prefill entpackt | nur bailingmoe3 (Ling-tiny, Ling-3.0-flash) | Ling-3.0-flash bleibt absorbiert (`LLAMA_MLA_MHA_MIN_TOKENS=0` im Rezept): 32k Zellen ohne KVFlash braeuchten mehr als 1 GiB fuer die entpackten K/V, der Prefill ist SSD-gebunden (Attention-Anteil geschaetzt unter 3 %) |
| top-k ueber das Vokabular | nur k <= 32; die anderen Rezepte nutzen den Server-Default top_k 40 und bleiben beim Radix-Sort (bei 248k und ~35 t/s unter 1 %) | - |
| get_rows schmal | alle Rezepte mit Backend-Sampling, wenn ein Client `top_k=0` schickt | - |

Die Hybrid-Modelle sampeln mit MTP/DFlash mehrere Tokens je Schritt, deshalb wirkt die EOG-Maske dort staerker als die reine Tokenzeit vermuten laesst. Im Journal der letzten 14 Tage liefen 757 Ling-, 209 Sage-, 56 MiMo-, 37 Clover- und 33 Qwen3.6-Anfragen ueber den Grammar-Pfad. Explizit gesetzt ist `LLAMA_REASONING_EOG_MASK_FAST=1` in `sage-a1.5`, `frognano-4b-2609`, `mimo-v2.6-9b`, `qwen3.6-35b-a3b-hybrid`, `clover-35b-a3b-hybrid`, `holo4-35b-a3b` sowie in `start1660.sh` und `start-frognano-4b.sh`; alle uebrigen Rezepte bekommen den Default 1.

Nachkontrolle mit den deployten Libs: Sage gleiche SHA wie im A/B; Mellum-MTP Drafts unveraendert (108/146, 110/144), Decode mit Abkuehlpausen 51,1 gegen 49,9 t/s (alt), ohne Pausen thermisch verrauscht.

Laeufe: `runs/o-*` (andere Modelle), `runs/dep2-*` (Deploy-Satz), `runs/mel*` (Mellum alt gegen neu).

# MLA-Decode-Kernel fuer Ling-3.0-tiny vom 2026-11-09

**Ergebnis: Ein eigener CUDA-Kernel fuer die MLA-Attention im Decode (D=576/512, 16 Koepfe auf einem latenten KV-Kopf, F16-KV) ersetzt den Tile-Kernel und ist auf der GTX 1660 Ti 2,3- bis 2,6-mal schneller (7,5k Kontext: 160,6 + 7,9 us -> 51,4 + 4,4 us je Layer inklusive Zusammenfuehren). Im Ling-tiny-Rezept: +8,4 % Decode bei 7,5k Kontext (128,4 -> 139,1 t/s), +1,9 % bei kurzem Kontext (144,8 -> 147,5 t/s), Prefill unveraendert. Hinter `GGML_CUDA_FA_MLA_DEC` (Default 0 = Tile-Kernel wie bisher).**

| Op-Zeit (test-backend-ops perf, us) | 1 Token | 2 | 4 | 9 | 32 |
|---|---|---|---|---|---|
| KV 1024: Tile / MLA | 45,9 / 20,0 | 49,7 / 27,3 | 90,8 / 42,5 | 178,4 / 93,7 | 459,9 / 301,4 |
| KV 7680: Tile / MLA | 168,6 / 65,8 | 245,8 / 112,7 | 415,5 / 209,4 | 932,7 / 580,4 | 3197 / 2272 |
| KV 16384: Tile / MLA | 336,7 / 127,6 | 520,4 / 230,2 | 857,5 / 430,6 | 1922 / 1230 | 6717 / 4835 |

Ende-zu-Ende (`ling-tiny`-Rezept mit den Knoepfen der GPU-Kernel-Runde und F16-KV, A/B/A/B, greedy):

| | ohne Spekulation | mit Spekulation (Rezept) |
|---|---|---|
| kurz, 3 Prompts x 256 Tokens | 145,8 -> 148,0 t/s (+1,5 %) | 144,8 -> 147,5 t/s (+1,9 %) |
| 7,5k Kontext, 128 Tokens | 128,8 -> 139,7 t/s (+8,5 %) | 128,4 -> 139,1 t/s (+8,4 %) |

Die ngram-Spekulation hat in diesen Laeufen praktisch nichts angenommen (255 Verify-Schritte fuer 256 Tokens); fuer Verify-Batches gilt die Op-Tabelle.

**Qualitaet** (`llama-perplexity` auf `long.txt`, 3 x 4096 Tokens, F16-KV, `-ub 4`, damit der Decode-Kernel greift; Referenz = Tile-Kernel mit `-ub 4`):

| | KLD | gleicher Top-Token | PPL-Verhaeltnis |
|---|---|---|---|
| MLA-Kernel | 0,0052 | 96,6 % | 0,998 +- 0,002 |
| Tile-Kernel mit `-ub 512` (Prefill-Pfad, Rauschboden) | 0,0111 | 95,1 % | 0,997 +- 0,003 |

Der neue Kernel weicht weniger vom heutigen Decode ab als der heutige Prefill-Pfad. Die Ausgabe-SHA aendert sich, ist aber zwischen Wiederholungen stabil.

**Warum der Tile-Kernel langsam war:** Er schiebt K und die Scores durch den Shared Memory und erreicht nur ~30 % der FP16-Rechenleistung; bei kurzem Kontext laufen ausserdem nur 4 Bloecke auf 24 SMs (37 us je Layer bei ~1k Kontext im Lauf).

**Der Kernel** (`ggml/src/ggml-cuda/fattn-mla-dec.cu`, Einstieg in `ggml_cuda_flash_attn_ext`): Jeder Warp rechnet 4 Koepfe eines Tokens, die Warps eines Blocks lesen dieselben K-Zeilen (ab dem zweiten aus L1), das V-Produkt nutzt die K-Register (V ist die Sicht auf die ersten 512 K-Werte). Je Schritt 8 KV-Zeilen mit 16-Byte-Loads; die 32 Scores eines Schritts werden mit einer transponierten Butterfly-Reduktion verteilt, sodass jede Lane genau einen haelt. Produkte laufen in half2 ueber Ketten von 9 je Lane (der Tile-Kernel rechnet ebenfalls halbe Produkte), danach float; V summiert 32 Zeilen in half2, dann float. Der KV-Bereich wird auf eine Welle von Bloecken verteilt (min. 32 Zeilen je Block), ein kleiner Kernel fuehrt die als normiertes half gespeicherten Teilergebnisse zusammen. Mehrere Tokens (Spekulation): 2 Tokens je Block, weitere in weiteren Bloecken.

Knoepfe: `GGML_CUDA_FA_MLA_DEC` (0/1, Default 0), `GGML_CUDA_FA_MLA_DEC_MAX_TOKENS` (Default 32, bis dahin schneller als Tile), `GGML_CUDA_FA_MLA_DEC_MIN_ROWS` (Default 32; 16-64 gleich, 128 kostet bei 1k Kontext 60 %). Greift nur bei F16-K/V mit V als Sicht auf K, Maske, ohne Sinks/ALiBi/Softcap und bei einem Vielfachen von 4 Koepfen je KV-Kopf; sonst Tile wie bisher. Q8_0-KV nimmt weiter den Tile-Pfad, das Rezept braucht also `CACHE_TYPE_K/V=f16`.

Verworfen beziehungsweise gemessen (Op-Zeit bei 7,5k, 1 Token, inkl. Zusammenfuehren):
- Erste Fassung (Q in Registern, 4 Zeilen je Schritt, 4-Byte-Loads): 72,6 us; 253 Register, 2 Warps je Scheduler, Issue-Slots zu 50 % belegt.
- Vorabladen der naechsten 4 Zeilen (Q dafuer in den Shared Memory): 75 us, keine Verbesserung.
- 16-Byte-Loads fuer K und Q: 72,8 us (LSU-Auslastung 63 -> 33 %, aber nicht der Engpass).
- 8 Zeilen je Schritt (doppelte Arbeit fuer die Latenzketten Shuffle/Max/Exp): 65 us. Gewaehlt.
- 4 Zeilen mit 168 Registern fuer 3 Bloecke je SM: 78 us, langsamer.
- Zusammenfuehren: 12 Teile je Thread liefen im seriellen Rest der `#pragma unroll 16`-Schleife (7,9 -> 4,4 us mit praedizierten 16er-Runden).

Rest: Der Kernel liegt bei ~57 % der FP16-Pipe (229 Register, 8 Warps je SM, Latenz der Shuffle-Ketten); das Zusammenfuehren kostet 4,4 us je Layer. Ling-3.0-flash (32 Koepfe je KV-Kopf) nutzt denselben Pfad (8 Warps je Block), ist aber SSD-gebunden.

Laeufe: `benchmark-results/gpu-kernels-20261109/runs/` (`ma*`/`mb*` ohne, `sa*`/`sb*` mit Spekulation; `mla-ab1.log`, `mla-ab2.log`). Tests: `test-backend-ops -o FLASH_ATTN_EXT -p hsk=576` 72/72 mit `GGML_CUDA_FA_MLA_DEC=1` (neue Faelle: 16 Koepfe auf einem KV-Kopf, KV bis 1024; Perf-Faelle KV 1024/7680/16384 x 1-32 Tokens).

# GPU-Kernels fuer Ling-3.0-tiny: Kopierpfad, Q6_K-MoE, gruppiertes Top-k, ssm_a, F16-KV vom 2026-11-09

**Ergebnis: Ling-3.0-tiny ist das am haeufigsten geladene CUDA-Modell (217 Ladevorgaenge in 14 Tagen, Koordinator) und liegt komplett auf der GPU, die Kernels bestimmen also direkt das Tempo. Fuenf Aenderungen bringen im Rezept mit Spekulation +6,6 % Decode bei kurzem Kontext (135,7 -> 144,7 t/s) und +10,0 % bei 7,5k Kontext (116,7 -> 128,5 t/s), A/B/A/B gegen die alten Binaries, Prefill unveraendert (~1215 t/s bei 7,5k). Die Ausgabe-SHA aendert sich nur durch den F16-KV-Cache.**

| Decode-Profil kurz (nsys, Knoten-Trace, 250 Tokens) | Anteil |
|---|---|
| Matvec (MMVQ/MMVF), 0,85 GB Gewichte je Token, im Mittel 205 GB/s | ~64 % der Kernelzeit |
| `quantize_q8_1`, 268 Aufrufe je Token | 7 % |
| D2D-Kopierknoten, 104 je Token | ~6 % |
| gruppiertes MoE-Top-k, 23 je Token | 3,6 % |
| MLA-Attention (4 Bloecke bei kurzem Kontext) | 3,4 % (bei 7,5k: 13 %) |
| Kernels je Token / davon kuerzer als 5 us | 1123 / 71 % |
| GPU leer zwischen zwei Tokens (Host) | ~0,5-0,9 ms |

Die Bandbreite: `lm_head` (Q6_K, 198 MB) laeuft mit 297 GB/s am Speicherlimit (6501 MHz, 312 GB/s), die gerouteten Q4_K-Experten mit 226 GB/s, Q8_0-K/V mit 241 GB/s.

**Aenderungen** (alle mit identischer Ausgabe-SHA ausser F16-KV):
- **Kopierpfad** (`ggml-cuda/cpy.cu`, `GGML_CUDA_CPY_2D_MIN_ROW_BYTES`, Default 0 = bisher): Die Fork-Abkuerzung ueber `cudaMemcpy2DAsync` kopierte den GDN-Conv-State (2048 Zeilen zu 12 Byte, 54 je Token) in 6,2 us je Kopie ueber die Copy-Engine. Schmalere Zeilen als die Schwelle nehmen jetzt den Kernel (nur F32/F16/BF16/I32, quantisierte Typen behalten den 2D-Pfad). 64: **+2,5 %**.
- **Q6_K-MoE-Matvec** (`ggml-cuda/mmvq.cu`, `GGML_CUDA_MMVQ_Q6_K_IDS_NCOLS1_ROWS`, Default 0 = eine Zeile je Block): Die Mehrzeilen-Variante war fuer MUL_MAT_ID bei Q6_K ausgeschlossen (bei Q4_K nicht). Mit K=512 hielt jeder Block zwei Superbloecke, 143 GB/s. 4 Zeilen: **+1,5 bis 2,8 %**. Q5_K/Q6_K ohne IDs mit 2 oder 4 Zeilen: kein Gewinn.
- **Gruppiertes Top-k** (`ggml-cuda/topk-moe.cu`, `GGML_CUDA_TOPK_MOE_GROUPED_FAST`, Default 0): Dynamische Indizes in Register-Arrays legten 48 Byte Stack an, jeder Schritt der abhaengigen Kette ging ueber den lokalen Speicher. Die Variante rechnet die Gruppen-Scores als segmentiertes Top-2 ueber 16 Lanes und indiziert nur noch statisch: 33 statt 80 Register. **+1,4 %**.
- **`ssm_a` auf der GPU** (`src/models/bailingmoe3.cpp`, `kimi-linear.cpp`, immer an): Das Gewicht war als `SSM_A` mit Op `SSM_SCAN` angelegt. Diese Form kann CUDA nicht, also lag es im CPU-Puffer, und der Scheduler kopierte es vor jedem Token 18 Mal synchron auf die GPU. Benutzt wird es in einem `MUL`, deshalb jetzt `SSM_A_NOSCAN` wie bei Qwen3.5/3.6. **+0,55 %**; gilt auch fuer Ling-3.0-flash.
- **F16-KV** (Rezept): Der KVFlash-Pool haelt 8192 MLA-Zellen auf der GPU (Q8_0 28,7 MiB, F16 ~54 MiB). Die Tile-Attention fuer D=576 wandelt Q8_0 vor jedem Token komplett nach F16 um (bei 7,5k 51 us je Layer). F16: **+4 %** bei 7,5k, kurz unveraendert. Nebenbefund: Mit Q8_0 waren zwei Langkontext-Laeufe nicht bit-gleich, mit F16 schon.

**Offene Hebel** (nicht umgesetzt, geschaetzt aus dem Profil):
- MLA-Decode-Attention (D=576/512, 16 Koepfe auf einem KV-Kopf): 165 us je Layer bei 7,5k, nur ~52 GB/s und weit unter dem FP16-Rechenlimit. Umgesetzt, siehe "MLA-Decode-Kernel fuer Ling-3.0-tiny" oben.
- `quantize_q8_1`: q/k/v jeder GDN-Schicht quantisieren dieselbe Aktivierung dreimal; teilen oder in `rms_norm` fusionieren: ~1,5-3 %.
- Host zwischen den Tokens: 6 weitere synchronisierte Eingabe-Uploads (`set_tensor` = Kopie plus `cudaStreamSynchronize`), `llama_batch_allocr::init` ~0,1 ms je Token bei einem Token, Pruefung der Graph-Eigenschaften: zusammen ~3-5 %.
- Kurze Elementkernel (`concat` -> `ssm_conv`, Sigmoid/Mul/Scale des Gates, `l2_norm`): 71 % der Starts sind kuerzer als 5 us, Fusion ~2-4 %.

Laeufe: `benchmark-results/gpu-kernels-20261109/runs/` (`lt-nsys`: Knoten-Profil, `lc-nsys`: 7,5k Kontext, `lt-cpu`: CPU-Samples, `ssma-*`, `r-*`, `c-*`, `t-*`, `kq8-*`/`kf16-*`, `fa*`/`fb*`: Endvergleich). Werkzeuge: `tools/decode_kernels.py` (Kernelanteile je Token aus nsys), `tools/cpu_samples.py` (CPU-Samples in der Host-Luecke). Tests: `test-backend-ops -b CUDA0` CPY 243/243 (mit Schwelle 64 und 100000), MUL_MAT_ID 863/863 (mit Q6_K-IDS 4).

# Schrumpfender VRAM bei W0: cuBLAS legt pro Graph-Capture einen Workspace an, vom 2026-11-09

**Ergebnis: Nicht der VMM-Pool war die Ursache, sondern cuBLAS. Ohne eigenen Workspace legt cuBLAS bei jeder Stream-Capture einen neuen Workspace an (4 MiB unterhalb von Hopper) und gibt ihn erst bei `cublasDestroy` frei. ggml ruft vor jedem GEMM `cublasSetStream` auf, und das setzt den Workspace auf den Default-Pool zurueck. Bei Qwen mit W0 laufen die 17-Token-Verify-Batches der ngram-Entwuerfe als CUDA-Graphen. Jeder Layer-Split, der dabei einen Float-Matmul ueber cuBLAS rechnet, haelt danach 4 MiB, auch wenn der Graph beim Phasenwechsel verworfen wird: rund 320 MiB je Anfrage mit 16er-Entwurf. Neu ist ein fester Workspace pro Stream (`GGML_CUDA_CUBLAS_WORKSPACE_MIB`, Default = Groesse des cuBLAS-Pools, 0 = altes Verhalten). Damit laeuft der W0-Robustheitstest fehlerfrei durch.**

| Qwen W0, 3 Prefetch-Slots, 12 Anfragen, Sampling abwechselnd | Treiberanteil ausserhalb von ggml ("other") | Ende |
|---|---|---|
| ohne Fix (auch: Fix-Binary mit `GGML_CUDA_CUBLAS_WORKSPACE_MIB=0`) | 114 -> 261 -> 583 -> 902 -> 1163 MiB | 609-MiB-Prefill-Puffer passt nicht mehr, Step-down auf 1536, danach HTTP 500 im Decode |
| mit Fix | 114 -> 261 MiB, danach konstant | fehlerfrei, ab der 6,1k-Anfrage zwei statt drei Slots |

- **Messung:** `GGML_CUDA_MEM_TRACE=1` (neu, Default aus, im Log ab `-lv 4`) protokolliert jeden ggml-Puffer, jedes Pool-Wachstum, jedes Verwerfen der Graphen und jede Graph-Instanziierung, die den Treiberanteil um 1 MiB oder mehr veraendert, jeweils mit dem freien VRAM. "other" ist belegt minus ggml-Puffer minus Pools. Der VMM-Pool waechst nur bis zur Hochwassermarke des Prefills (104 MiB).
- **Eingrenzung:** Teuer waren genau die 17-Token-Graphen (82 je Decode-Phase, je 3,9-4,0 MiB), die 1- und 5-Token-Graphen kosteten nichts. Ein Backtrace von `cublasSetStream` waehrend einer Capture zeigt `ggml_cuda_mul_mat_cublas` aus `ggml_cuda_compute_forward`. Isoliert (`cublasSgemm` in 20 Graph-Captures) bleiben 80 MiB auch nach dem Zerstoeren der Graphen belegt, mit `cublasSetWorkspace` sind es 0 MiB. Die Gegenprobe mit derselben Binary und `..._MIB=0` bringt das Leck zurueck.
- cuBLAS startet seine Kernels ueber die Driver-API. `cudaGraphKernelNodeGetParams` liefert fuer sie keinen Funktionszeiger, und eine Kernelliste ueber die Runtime-Zeiger uebersieht sie. Die erste Zuordnung (MMQ in allen teuren Graphen) war deshalb nur eine Korrelation.
- **Betroffen** sind Konfigurationen, deren Verify-Splits als CUDA-Graph laufen und einen Float-Matmul ueber cuBLAS enthalten. Die agollm-Rezepte von Qwen und Clover (W4) sind es nicht: Dort laufen diese Splits eager (MUL_MAT_ID mit Warm-Slots). In 18 Anfragen blieb der Treiberanteil mit und ohne Fix bei 105 MiB, der Prefill war identisch, Decode 36,8 / 37,0 t/s. SenseNova (ngram-simple + MTP) blieb ebenfalls flach.
- **W0 bleibt keine Alternative zu W4.** Der Treiber haelt danach ~260 MiB fuer bis zu ~2200 gleichzeitig lebende Graph-Instanzen. Das ist eine Hochwassermarke, die wiederverwendet wird. Fuer den dritten Slot fehlen dann ~40 MiB. Mit drei Slots ist der Prefill um 11-14 % schneller als bei W4 (1,2k / 2,6k / 3,4k: 364 / 637 / 451 gegen 329 / 561 / 403 t/s), mit zwei Slots nicht mehr (349 / 538 / 405 und 6,1k 572 gegen 335 / 569 / 404 / 596 t/s). Decode ist gleich (36,6 gegen 37,0 t/s).

**Codeaenderungen** (Fork, nicht committet; nicht in `workers/llama`, weil die aktuellen Rezepte nicht betroffen sind und die dortige `libggml-cuda` vom 2026-11-06 stammt):
- `ggml-cuda/common.cuh`, `ggml-cuda.cu`: `ggml_backend_cuda_context::cublas_set_stream(device, stream)` ersetzt die vier `cublasSetStream`-Aufrufe (`mul_mat_cublas`, `out_prod`, `exl3`, `solve_tri`). Der Workspace pro Stream wird beim ersten GEMM per `cudaMalloc` angelegt und im Kontext-Destruktor freigegeben. Scheitert `cudaMalloc`, behaelt dieser Stream den Default-Pool (Warnung). HIP/MUSA unveraendert.
- `GGML_CUDA_MEM_TRACE`: die Speicherspur oben.
- `test-backend-ops -b CUDA0`: MUL_MAT 1177/1177, OUT_PROD 71/71, SOLVE_TRI 24/24.

Laeufe: `benchmark-results/bigmodel-opt-20261109/runs/vt-*` (`vt-w0-n3b`: Spur, `vt-w0-n3-fix`/`-final`: Fix, `vt-w0-n3-ws0`: Gegenprobe, `vt-w4-old`/`-fix`: Produktionsrezept), Einzeltests in `tools/vram/` (`cb.cu`: cuBLAS in Graph-Captures, `g.cu`/`s.cu`/`l.cu`: Graph-Speicher ohne cuBLAS, `gg.cpp`: ggml-Graphen).

# Grosse Modelle: zweiter und dritter Experten-Prefetch-Slot im Prefill, Kolibri-Fault-Pfad vom 2026-11-09

**Ergebnis: Der Prefill der 35B-MoE-Modelle mit DFlash-Draft (Qwen3.6, Clover) lief mit nur einem Prefetch-Slot fuer die Experten-Uploads ueber PCIe. Upload und Matmul wechselten sich deshalb strikt ab: Im nsys-Profil eines 3,4k-Prompts belegte die Kopie 5,96 s und die Kernels 4,8 s, ueberlappt haben sie sich nur 1,2 s. Mit 4 statt 8 Warm-Slots passt ein zweiter Slot: Prefill +15 bis +28 %, Decode -4 bis -5 % (Entscheidung des Nutzers: uebernommen). Nex und Sage hatten schon zwei Slots und bekommen ohne Decode-Preis einen dritten: Prefill bis +22 % bzw. +14 %. Kolibri uebernimmt die Ling-Sieger `LLAMA_EXPERT_FADVISE=1` und `GGML_CPU_EXPERT_FAULT_TOUCH=0`: Decode +3,7 bis +8,0 %, Prefill +10 bis +17 %. In allen Armen ist die Ausgabe-SHA innerhalb einer Konfiguration identisch.**

| Prefill (t/s, Worker-Libs, Rezept vorher -> nachher) | ~2,6k Tokens | ~3,4k Tokens |
|---|---|---|
| Qwen3.6-35B-A3B (W8 -> W4, 1 -> 2 Slots) | 438 -> **562** | 339 -> **401** |
| Clover-35B (W8 -> W4, 1 -> 2 Slots) | 439 -> **564** | ~345 -> **401** |
| Nex-N2.5-mini (2 -> 3 Slots) | 553 -> **670** | 417 -> **464** |
| Sage-A1.5 (2 -> 3 Slots) | 602 -> **664** | 421 -> **456** |

**Warum nur ein Slot.** `ggml_backend_sched_prefetch_init` legt Slot 0 bei der Reservierung an, weitere Slots erst im ersten Prefill aus dem dann freien VRAM, und nur wenn `Slotgroesse + 256 MiB` frei sind. Der groesste Experten-Tensor von Qwen (Q6_K-`down` in einigen Layern) braucht 210 MiB. Mit S=20, W=8 und dem DFlash-Draft waren beim Anlegen nur 124 MiB frei (`expert prefetch reduced to 1 slot(s)`). Die Meldung nennt jetzt Slotgroesse, freien VRAM und Headroom. Die Zeitachse eines Layers (~149 ms) zeigt die Folge: Der Gate-Upload laeuft parallel zu Attention/GDN, der Up-Upload startet aber erst nach dem Gate-Matmul und der Down-Upload erst nach dem Up-Matmul. Holo4, Nex und Sage haben ohne Draft genug VRAM und liefen schon mit zwei Slots, Holo4 gleicher Bauart wie Qwen mit 614 statt 438 t/s.

| Qwen gemischte Last (A/B/A/B, Prompts 1,1k/2,6k/3,4k/6,2k plus Decode 256 Tokens, Spekulation an) | A: W8, 1 Slot | B: W4, 2 Slots, Headroom 64 |
|---|---|---|
| Prefill 1,1k | 287 / 285 | 329 / 329 (**+15 %**) |
| Prefill 2,6k | 438 / 437 | 563 / 560 (**+28 %**) |
| Prefill 3,4k | 339 / 338 | 405 / 405 (**+20 %**) |
| Prefill 6,2k (2 Ubatches) | 473 / 474 | 597 / 595 (**+26 %**) |
| Decode-Mittel | 45,3 / 44,4 | 42,4 / 43,1 (**-4,7 %**) |
| Decode ohne Spekulation (eigene A/B/A/B) | 37,1 / 36,7 | 36,1 / 34,7 (**-4,0 %**) |

  Je Slot braucht es etwa vier Hot- oder Warm-Slots pro Layer (72,9 MiB je Slot ueber alle Layer). S=16 statt W4 kostete im Decode -3,4 % bei gleichem Prefill, W0 mit drei Slots brachte +45 % Prefill, scheiterte aber nach einigen Anfragen (siehe unten). Beispielrechnung fuer den Nutzer: 2,6k-Prompt plus 500 Tokens Antwort wird 0,8 s schneller, 1k-Prompt plus 900 Tokens Thinking 0,5 s langsamer.

| Dritter Slot (nur im Prefill belegt, kein Decode-Preis) | 1,1k | 2,6k | 3,4k | 6,2k |
|---|---|---|---|---|
| Nex 2 -> 3 | 346 -> 361 | 553 -> 674 (**+22 %**) | 417 -> 463 | 604 -> 723 (**+20 %**) |
| Sage 2 -> 3 | 334 -> 334 | 602 -> 668 (**+11 %**) | 421 -> 453 | 640 -> 730 (**+14 %**) |
| Holo4 2 -> 3 (Headroom 128) | 329 | 679, spaeter 612 | 450, spaeter 426 | 632 |

  Holo4 fiel im Robustheitstest nach einigen Anfragen auf zwei Slots zurueck und bleibt beim Rezept. Robustheitstest: je 12 Prefills und Decodes mit abwechselnd greedy und Rezept-Sampling (mit Backend-Sampling loest ein Sampler-Wechsel eine Neureservierung aus): Qwen W4, Nex, Sage, Holo4 ohne Fehler.

| Kolibri-1 (A/B, Seiten-Cache vor jedem Arm geleert) | Decode A -> B | Prefill 1k-Prompt A -> B |
|---|---|---|
| Paar 1 (A1/B1, mlock 3,84 GiB) | 15,66 -> 16,92 (**+8,0 %**) | 59-64 -> 71-73 (**+17 %**) |
| Paar 2 (B2/A2, mlock 12 GiB wie im Dienst) | 17,08 -> 17,71 (**+3,7 %**) | 63-64 -> 70 (**+10 %**) |

  B = `LLAMA_EXPERT_FADVISE=1` + `GGML_CPU_EXPERT_FAULT_TOUCH=0`. Die Fault-Wartezeit faellt von 184 s auf 0,16 s (Thread-Summe). Paar 2 lief B vor A, die SSD-Drift beguenstigt also A2.

**Codeaenderungen** (Fork, nicht committet; Libs in `workers/llama`, ORIGIN-Eintrag `bigmodel-prefetch=20261109T155837Z`):
- `GGML_SCHED_PREFETCH_HEADROOM_MIB` (`ggml/src/ggml-backend.cpp`, Default 256 = bisher): freier VRAM, der neben einem zusaetzlichen Prefetch-Slot bleiben muss. Qwen/Clover setzen 64; mit W4 sind 416 MiB frei, nach Slot 1 bleiben 206 MiB fuer den MMQ-Pool.
- Die Warnung `expert prefetch reduced to N slot(s)` nennt Slotgroesse, freien VRAM und Headroom.
- `llama_context::sched_reserve` gibt die Prefetch-Slots vor der Worst-Case-Reservierung frei, wie es `set_runtime_ubatch` schon tat. Ein Sampler-Wechsel kann die Reservierung mitten im Decode ausloesen. Die Slots entstehen beim naechsten Prefill neu.

**Verworfen, mit Zahlen** (Patches in `benchmark-results/bigmodel-opt-20261109/rejected-*.patch`):
- `LLAMA_EXPERT_PREFILL_COUNT_SKIP`: Mit Warm-Slots haengt im Prefill an jedem MoE-Layer ein CPU-`MOE_COUNT`, und bei `ADAPT=0` werden diese Zaehlungen gar nicht verwendet (`admit_graph` ist bei breiten Graphen false). Ohne den Op und den GPU-Sync pro Layer wurde der Prefill aber **langsamer**: -10 % (2,6k), -8 % (3,4k), mit einem und mit zwei Slots. Der Sync haelt den Host-Loop zurueck, das ordnet die Uploads guenstiger.
- `GGML_CPU_EXPERT_FAULT_ORDERED` (ein Thread gibt die Hinweise aller fehlenden Slabs in Dateireihenfolge): Kolibri-Prefill -14 % (3,4k) und -30 % (1k). Der eine Thread wird selbst zum Engpass (Seitenallokation, Reclaim), die anderen warten an der Barriere.
- Privater O_DIRECT-Puffer fuer den SSD-Prefill: Die SSD ist ueber die volle Modellspanne selbst langsam. `tools/bench_odirect_span.c`, Kolibri-GGUF, Zufallsreads 1 MiB: 1,39 GB/s ueber 8 GiB, 0,83-0,87 GB/s ueber 44 GiB (8, 16 oder 32 Threads, 128 KiB oder 1 MiB). Das ist die In-situ-Rate von Ling und Kolibri; der Page-Cache-Pfad ist nicht die Grenze. Ein einzelner sequenzieller Strom schaffte 1,1-1,8 GB/s, zwei bis vier parallele nur 0,62-0,66 GB/s (Laufwerk `K3`, `hmpre=0`).

**Fallstricke der Messung:**
- Die Login-Shell hat `ulimit -l` 3,84 GiB, der agollm-Dienst `LimitMEMLOCK=infinity`. Ohne Anheben scheitert der Kolibri-RAM-Lock (`mlock failed after 3.84 GiB`) und das `cudaHostRegister` des Modells. `tools/arm.sh` setzt das Limit per `sudo -n prlimit`.
- nsys 2022.4 findet seinen Importer nicht; `/usr/lib/nsight-systems/host-linux-x64/QdstrmImporter -i prof.qdstrm` direkt aufrufen, dann `nsys export --type sqlite`. Auswertung: `tools/nsys_window.py`.
- `LLAMA_EXPERT_STATS=1` schreibt beim Beenden per SIGTERM nichts.
- Mit W0 schrumpft der freie VRAM von Prefill zu Prefill (240 -> 230 -> 120 MiB), bis der Prefill-Puffer (609 MiB) beim Phasenwechsel nicht mehr passt. Geklaert und behoben: cuBLAS-Workspace pro Graph-Capture (Abschnitt "Schrumpfender VRAM bei W0").

Messprogramme: `benchmark-results/bigmodel-opt-20261109/tools/` (`arm.sh`, `mbench.py` mit `--sampling alt`, `kolibri_fault.sh`, `qwen_prof.sh`, `qwen_pp*.sh`, `qwen_tg*.sh`, `qwen_final.sh`, `robust.sh`, `span_bench.sh`, `nsys_window.py`), Laeufe in `runs/`. Ein Haengenbleiber vom Vortag (`llama-cli`-Smoke-Test im Interaktivmodus auf `/dev/null`, 17 h, 95 % eines Kerns, 68-GB-Log) wurde vor den Messungen beendet.

# Der Eingriff in die Fault-Phase: die Hinweise stehen lassen, den Touch-Pass streichen vom 2026-11-08

**Ergebnis: der freigegebene Eingriff - die fehlenden Cold-Slabs ueber einen atomaren Index verteilen statt statisch round-robin - ist implementiert und wirkt, bringt aber nur +3,5 % (7,36 gegen 7,11 t/s). Der Hebel ist ein anderer: der Touch-Pass. Die Fault-Phase besteht aus zwei Teilen, der Residenzpruefung mit Device-Hinweis (`posix_fadvise(WILLNEED)`) und dem Touch-Pass, der die Slabs einholt und danach an der Barriere wartet. **Loescht man nur den Touch-Pass (`GGML_CPU_EXPERT_FAULT_TOUCH=0`), holen die Hinweise die Daten weiterhin asynchron und tief in die Device-Queue, aber die Rechnung wartet nicht mehr an der Barriere auf den langsamsten Thread: Decode +14,6 % im frischen Zustand (8,00 gegen 6,97 und 6,99 t/s) und +13,3 % im belasteten Zustand (8,53 und 8,14 gegen 7,36 t/s), der Prefill bleibt bei 36,3 t/s, die Ausgabe-SHA sind in allen Armen identisch.** Der Eingriff in die Verteilung ist damit nicht der Produktionshebel, die reine Weglassung des Touch-Passes ist es - und sie ist eine Konfigurationszeile, kein Umbau.**

| Decode Runde 10 (frischer Cache, MEAN tg, go/code/essay, 256 Token je Prompt) | tg t/s | go | code | essay | fehlende Slabs | Fault-Wait | gegen die eingeklammerte Basis |
|---|---|---|---|---|---|---|---|
| a statisch (Basis) | 7,25 | 7,80 | 6,85 | 7,11 | 23,54 % | 115.564 ms | - |
| b dynamisch | 7,36 | 8,49 | 6,83 | 6,77 | 21,17 % | 119.780 ms | **+3,5 %** |
| c statisch (Basis) | 6,97 | 8,16 | 6,35 | 6,39 | 21,14 % | 82.645 ms | - |
| d nur Hinweise | 8,00 | 8,87 | 7,78 | 7,34 | 20,05 % | 201 ms | **+14,6 %** |
| e Schwelle 16 | 8,22 | 9,81 | 7,44 | 7,41 | 0 % | 0 ms | +17,8 % |
| f statisch (Basis) | 6,99 | 7,62 | 6,59 | 6,75 | 20,81 % | 80.243 ms | - |

| Decode Runde 15 (belasteter Cache, gleicher Aufbau) | tg t/s | go | code | essay |
|---|---|---|---|---|
| nur Hinweise | 8,53 | 8,87 | 8,29 | 8,42 |
| statisch (Basis) | 7,36 | 8,56 | 6,37 | 7,14 |
| nur Hinweise | 8,14 | 8,59 | 7,95 | 7,90 |

  Die drei Basisarme in Runde 10 (7,25 / 6,97 / 6,99) sind die Kontrollgruppe: jede Variante sitzt zwischen zwei Basisarmen, der Vergleich gilt gegen deren Mittel (b gegen a und c: 7,11; d und e gegen c und f: 6,98). Der Eingriff ist in `ggml_fault_expert_slabs` (`ggml/src/ggml-cpu/ggml-cpu.c`): die Threads schreiben jeden fehlenden Slab in eine geteilte Liste und nehmen sie nach einer Barriere einzeln von dort, statt jeden nur die eigenen Experten zu faulten. **Er wirkt, ist aber der kleinere Hebel.** Der Grund steht in den Phasenzeiten aus Runde 7b: von den 91 ms "Rest" je Token sind nur rund 13 ms die nachweisbare Touch-Wartezeit - der Rest ist die Barriere selbst. Die Verteilung des Touchs auf acht Threads zu optimieren kann deshalb hoechstens einen Teil dieser 13 ms holen; die Barriere wegzunehmen holt die ganzen 91 ms.

**Die Schwellenvariante ist ein Gegenbeispiel zur Nachfrage-Variante, obwohl beide im frischen Zustand gleich gut dastehen.** `GGML_CPU_EXPERT_FAULT_MIN_TOKENS=16` laesst die ganze Fault-Phase fuer Knoten mit einem Token entfallen (Runde 10: 8,22 t/s, +17,8 %), der Kernel laedt die Slabs beim Zugriff nach. Im belasteten Zustand ist dieselbe Konfiguration aber **28 % langsamer** (Runde 14: 5,14 und 4,89 gegen 7,10 t/s statisch): der Page-Fault landet jetzt im Rechenpfad, und steht der Cache unter Druck, kostet jeder Fault zusaetzlich den Reclaim. Die Variante "nur Hinweise" leidet nicht darunter, weil die Reads asynchron im Geraet stehen und die Rechnung nicht auf sie wartet.

| Zustand | statisch | dynamisch | nur Hinweise | Schwelle 16 |
|---|---|---|---|---|
| frischer Cache (Runde 10) | 6,97 - 7,25 | 7,36 | **8,00** | 8,22 |
| belasteter Cache (Runde 14/15) | 7,10 / 7,36 | - | **8,53 / 8,14** | 5,14 / 4,89 |

**Was der belastete Zustand ist.** Ab dem Neustart am 2026-11-08 um 15:26 kippte das Verhalten der Maschine: derselbe Arm las dieselbe Byte-Menge (129 GB) mit derselben aktiven Geraeterate (1017 MB/s), aber die SSD war in 242 von 286 Proben leer statt in 25 von 154. **Der Prozess wartet, waehrend das Geraet nichts liefert** - der Engpass war nicht das Geraet. Ausgeschlossen als Ursache: die CPU-Temperatur (Mittel 89-93 Grad, Maximum 103-109 Grad in allen Armen), die SSD-Temperatur (41 Grad, keine Drosselung, keine Warnzeit), der Swap (20,7 von 20,9 GB frei) und konkurrierende Prozesse (agollm gestoppt, keine weiteren Worker). Zwei Fehler in der Messkette wurden dabei gefunden und behoben: ein liegengebliebener Messserver blockierte den VRAM ("unable to allocate CUDA0 buffer"), seitdem prueft jedes Messskript den VRAM vor dem Arm; und nach einem Prefill-Arm (50 GB gelesen) reicht der 48-GB-Cache-Buster nicht mehr, weil die Bloecke den Device-Cache fuellen - solche Arme sind nicht mit den uebrigen vergleichbar.

| Prefill (5192 Token, Cache vor dem Arm geleert) | pp t/s | Ausgabe-SHA |
|---|---|---|
| statisch (Runde 10) | 36,3 | a8933235e37195a3 |
| nur Hinweise (Runde 10) | 36,3 | a8933235e37195a3 |
| Schwelle 16 (Runde 11) | 36,4 | a8933235e37195a3 |

  Der Touch-Pass ist also auch im Prefill entbehrlich: die Hinweise allein ergeben dieselbe Rate bei 56 % fehlenden Slabs. Die Schwelle fasst den Decode-Knoten nicht an (ein Token je Knoten), den Prefill-Knoten schon (2048 Tokens je Knoten, 73 % fehlende Slabs in Runde 11) - so bleiben beide Phasen bei ihrer jeweiligen Bestform.

**Produktionsempfehlung: `GGML_CPU_EXPERT_FAULT_TOUCH=0`.** Der Schalter liegt in `libggml-cpu.so.0` und muss mit der Bibliothek in den agollm-Worker (`workers/llama/`); das Rezept setzt ihn neben `GGML_CPU_EXPERT_READAHEAD`. Die drei Schalter sind in `ARCHITECTURE.md` Abschnitt 3 beschrieben, alle mit dem bisherigen Verhalten als Vorgabe.

**Der Rollout ist vor dem Produktionseinsatz geprueft (Runde 16).** Der Worker in agollm laeuft nicht mit dem Build des Forks, sondern mit vendorierten Bibliotheken (libllama und libggml-cuda vom 06.11., libggml-base vom 02.11.). Deshalb wurde die Kombination aus dem vendorierten Stand und der neuen libggml-cpu vorab gemessen: das vendoriert gebaute llama-server mit der neuen Bibliothek gegen den alten Worker-Stand, echtes Rezept, Cache vor jedem Arm geleert, Greedy-Ausgabe per SHA verglichen.

| Runde 16 (Produktionskombination) | tg t/s | fehlende Slabs | Fault-Wartezeit | Ausgabe-SHA |
|---|---|---|---|---|
| vendoriert (06.11.) | 6,86 | 21,65 % | 89.305 ms | 3x identisch |
| neue Lib, ohne Schalter | 7,10 | 20,54 % | 86.199 ms | 3x identisch |
| **neue Lib, `GGML_CPU_EXPERT_FAULT_TOUCH=0`** | **7,83** | 20,10 % | **204,7 ms** | 3x identisch |

  Vor dem Kopieren geprueft: die neue Lib braucht kein Symbol, das das vendoriert gebaute libggml-base (02.11.) nicht auch hat (45 ggml_-Importe, alle vorhanden); die Importe von libllama und libggml-cuda sind mit der neuen Lib genauso aufgeloest wie mit dem alten Stand, es kommt kein neues Symbol dazu; der Resolver moe_file_resolver liegt im vendorierten libllama an derselben Adresse (0x149bd0) wie im Fork-Build, also dieselbe ABI. Der erste Kopierversuch hat den Symlink des Build-Verzeichnisses statt der Datei kopiert und damit einen toten Symlink im Worker hinterlassen - das Skript kopiert jetzt mit -L und prueft die Ziel-Datei.

**Im laufenden Dienst gemessen (Produktions-A/B/A).** Der Worker im Dienst laeuft mit dem echten Rezept (RAM-Lock 12 GiB, Hot-Set S=12, FADVISE an); die Messung lief direkt am Worker-Port 18080, weil der Router bei den Chat-Werkzeugen in eine Schleife laeuft und den Vergleich gestoert haette. Je Arm Dienstneustart, Worker ueber den Preload-Endpunkt geladen, dann drei Anfragen mit dem Benchmark-Prompt "go" (256 Tokens, greedy, Cache-Waerme wie im Dienst).

| Produktions-A/B/A | 1. Anfrage | 2. Anfrage | 3. Anfrage | Mittel 2+3 | Ausgabe-SHA |
|---|---|---|---|---|---|
| nur Hinweise (Schalter 0) | 8,39 | 11,99 | 12,65 | **12,32** | 8510841615eb2a81 |
| Touch-Pass (Schalter 1) | 7,64 | 11,16 | 10,52 | 10,84 | 8510841615eb2a81 |
| nur Hinweise (Schalter 0) | 9,06 | 12,28 | 12,32 | **12,30** | 8510841615eb2a81 |

  Die beiden Hinten-Arme liegen bei 12,32 und 12,30 t/s, der Touch-Pass-Arm bei 10,84 t/s: **+13,6 %** gegen den eingeklammerten Mittelarm, mit identischem Text in allen neun Anfragen (SHA 8510841615eb2a81, derselbe Wert wie in den Messarmen und im Sandbox-Test). Die erste Anfrage nach dem Neustart ist immer langsamer, weil der Cache erst gefuellt wird - die Folgeanfrage ist der Zustand, der im Dienst zaehlt.

Messprogramme: `tools/round10.sh` (Varianten des Fault-Pfads, Decode und Prefill), `tools/round11.sh` (Verifikation der Schwelle), `tools/round12.sh` bis `tools/round15.sh` (Ausreisser, Zustandsvergleich und der finale A/B/A-Vergleich), `tools/summarize_round89.py` (t/s, SSD-Rate, Queue-Depth, Temperatur je Arm), `tools/vendor_fault_switch.sh` (gezieltes Kopieren der Bibliothek in den Worker).

# Die Fault-Phase trennt I/O und Rechnen: ohne sie +18 % Decode, aber -56 % Prefill vom 2026-11-07

**Ergebnis: der Decode wartet nicht an der SSD, sondern an der Barriere hinter der Fault-Phase. Abschalten der expliziten Fault-Phase (`GGML_CPU_EXPERT_READAHEAD=0`) bringt gepaart +18,2 % Decode (8,33 gegen 7,01 und 7,08 t/s, Ausgabe-SHA in allen Armen identisch), kostet aber im Prefill 56 % (14,4 gegen 32,8 t/s). Der Unterschied ist die Queue-Depth: die `posix_fadvise(WILLNEED)`-Hinweise der Fault-Phase fuellen die Device-Queue (qd 205, 818 MB/s), der bedarfsgesteuerte Kernel-Readahead laesst sie leer (qd 3,8, 419 MB/s). Im Decode ist die tiefe Queue kein Vorteil, weil die Barriere hinter der Fault-Phase das Rechnen erst nach dem Nachladen beginnen laesst; im Prefill ist sie der ganze Unterschied. Die beiden anderen Kandidaten sind damit tot: der VRAM-Hot-Set kann die Cold-Slabs strukturell nicht abdecken (Top-12 trifft 23,1 %, Top-16 26,4 %, Top-32 36,7 % der Selektionen), und der RAM-Lock haelt die falschen Experten fest (die fehlenden Slabs sinken nur von 20,59 % auf 19,62 %). Der Arbeitssatz des Decodes ist 55 bis 64 GiB bei 30 GiB RAM - der Decode ist ein Streaming-Workload, und die Frage ist nur, wie die Schreibspitze behandelt wird.**

| Decode Runde 8 (MEAN tg, go/code/essay, 256 Token je Prompt) | tg t/s | go | code | essay | SSD MB/s | qd | fehlende Slabs |
|---|---|---|---|---|---|---|---|
| Basis A | 7,01 | 8,21 | 6,29 | 6,54 | 862 | 7,13 | 21,08 % |
| **ohne Fault-Phase** | **8,33** | **10,17** | **7,46** | **7,37** | 810 | 3,28 | - |
| Basis B | 7,08 | 7,88 | 6,65 | 6,73 | 870 | 6,27 | 20,69 % |

  Die Fault-Phase ist der Block in `ggml_compute_forward_moe_cold`, der vor der Rechnung die Cold-Slabs prueft (`mincore`), dem Geraet die Reads vorlaeuft (`posix_fadvise(WILLNEED)` je 128-KiB-Chunk) und sie dann mit einem Touch-Pass einholt; danach kommt die Barriere. Der Arm ohne sie laesst den Kernel die Slabs beim Zugriff nachladen. Beide Basisarme stimmen auf 7,01 und 7,08 t/s, der Variantenarm liegt zwischen ihnen: **+18,2 % gegen Basis A, +17,7 % gegen Basis B** - der Unterschied ist also nicht der thermische Drift, den der Arm zwischen zwei Basen eingeklammert hat. Die Ausgabe-SHAs sind in allen drei Armen identisch (`8510841615eb2a81`, `5f8f0f8d01004f3b`, `2ba13b0b87b14003`): der Eingriff aendert nur den I/O-Pfad, nicht die Rechnung.

| Prefill Runde 9 (5192 Token, Cache vor dem Arm geleert) | pp t/s | SSD MB/s | IOPS | qd | Ausgabe-SHA |
|---|---|---|---|---|---|
| Fault-Phase an | **32,8** | 817,9 | 7.142 | **205,5** | a8933235e37195a3 |
| Fault-Phase aus | 14,4 | 418,8 | 48.487 | 3,84 | a8933235e37195a3 |

  Der Prefill braucht die Hinweisphase, weil sie die Geraete-Queue tief fuellt: ein Prefill-Batch beruehrt je Layer fast alle 512 Experten, die Hinweise legen die Reads des ganzen Layers vor, und das Geraet laeuft mit 818 MB/s. Ohne die Hinweise bleibt die Queue bei qd 3,8, das Geraet liefert nur 419 MB/s, und der Prefill braucht 1,8-mal so lange. Im Decode ist es umgekehrt: dort beruehrt ein Knoten nur acht Experten, die Queue ist mit den Hinweisen nicht tiefer als mit dem Kernel, und die Barriere kostet die Ueberlappung von I/O und Rechnen. **Der Hebel ist deshalb nicht "Fault-Phase an" oder "aus", sondern "welche Phase fuer welche Knotengroesse"** - genau das setzt der Eingriff in Runde 10 um.

**Der VRAM-Hot-Set ist als Hebel tot - offline geprueft, ohne Messlauf.** Das Chat-Profil des Rezepts (14 agollm-Prompts, 3,3k Tokens, 479 verschiedene Experten je Layer) deckt mit den Top-12 je Layer 23,1 % der Selektionen. Das Profil aus dem Benchmark selbst (`LLAMA_EXPERT_USAGE`, `LLAMA_EXPERT_USAGE_MODE=session`) deckt 22,7 % - **die Heat-Datei ist also fast optimal, es gibt nichts zu verbessern**. Selbst das Profil trifft den Nachbarprompt nur zu 12,8 %, weil Lings Routing sehr flach ist: 512 Experten, Top-8, und die Verteilung hat kaum eine Zipf-Form.

| S (Slots je Layer) | Abdeckung der Selektionen | VRAM-Bedarf | erreichbar? |
|---|---|---|---|
| 8 | 19,1 % | 1,06 GiB | ja |
| 12 (Auto-Fit) | 23,1 % | 1,60 GiB | ja |
| 16 | 26,4 % | 2,13 GiB | nein: 2,13 GB frei, 2,27 GiB noetig |
| 32 | 36,7 % | 4,26 GiB | nein |
| 64 | 51,3 % | 8,51 GiB | nein |

  Der Auto-Fit sitzt bei S=12 (`init: AUTO-FIT ENGINE -> set S = 12 (Free VRAM: 2.13 / 5.61 GB, per-slot size: 136.23 MB)`), und der geklemmte S=16-Arm aus Runde 6 (6,96 t/s) ist deshalb sinnlos: selbst S=16 bruechte nur 26,4 % Abdeckung, und S=16 passt nicht in den VRAM. Der Versuch mit einem zum Benchmark passenden Heat-Profil (`LLAMA_EXPERT_HOT=profiles/profile_bench.csv`, Abdeckung 22,7 %) brachte 7,16 t/s gegen 7,01 und 7,08 der Basis - keine Wirkung, dazu ein **anderer Ausgabe-SHA** (`e53738a670b758a9` statt `8510841615eb2a81`): die Ausgabe haengt am VRAM-Hot-Set, weil die heissen Experten auf der GPU und die kalten auf der CPU gerechnet werden, und das Rundungsunterschied ist. Ein Profilwechsel ist damit keine Messung mit identischer Ausgabe, sondern ein anderes Modell im Wortlaut.

**Der RAM-Lock haelt die falschen Experten fest.** Der Lock nimmt die 94 Experten mit dem hoechsten Seed-Score (die besten nach dem Chat-Profil) und haelt 12,04 GiB mit `mlock` im RAM. Der Decode verlangt aber gerade die *anderen* Experten: die fehlenden Slabs sinken nur von 20,59 % auf 19,62 %, die Wanduhr von 7,02 auf 7,09 t/s (+1,0 %, innerhalb der Drift). Zum Vergleich: der Prefill braucht den Lock (+15,3 %), weil dort dieselben Experten wiederholt werden.

**Der Arbeitssatz des Decodes ist grosser als der RAM.** Das Benchmark-Profil zaehlt 16.537 Experten-Layer mit je 3,41 MB (136,23 MB je Slot ueber alle 40 Layer) = **55,0 GiB**; das Chat-Profil 19.156 = 63,7 GiB. Der RAM hat 30 GiB, davon rund 26 GiB Page-Cache. Der Decode kann den Arbeitssatz also nicht einloesen, er streamt - die Frage ist nur, ob das Geraet die Spitze vertraegt.

| Thread-Sweep Runde 9 (Decode, Fault-Phase aus) | tg t/s |
|---|---|
| 8 Threads | 6,41 und 7,66 (zwei Arme, gleiche Konfiguration) |
| 12 Threads | 5,39 |
| 16 Threads | 2,8 (abgebrochen) |

  Die Maschine hat 8 physische Kerne (16 logische CPUs, `nproc` = 16). Mehr Threads als physische Kerne machen den Decode langsamer, nicht schneller - die I/O-Wartezeit laesst sich mit den Rechenkernen nicht beliebig ueberdecken, und SMT kostet Rechenleistung. **Der Rezeptwert 8 bleibt richtig.** Der Sweep zeigt zugleich die Messunsicherheit dieser Maschine: derselbe Arm liefert 6,41 und 7,66 t/s (Tctl zwischen 94 und 105 Grad). Nur gepaarte Vergleiche zaehlen, die Absolutwerte sind ohne Belastung des Rezeptes zu pessimistisch.

Messprogramme: `tools/round8.sh` (Decode-Varianten), `tools/round9.sh` (Prefill-A/B und Thread-Sweep), `tools/heat_coverage.py` und `tools/heat_cross.py` (Abdeckung der Heat-Dateien offline, ohne Messlauf), `tools/summarize_round89.py` (t/s, SSD-Rate, Queue-Depth je Arm). Die Rohdaten liegen in `runs/r8d-*/` und `runs/r9d-*/`, `runs/r9p-*/`; das Benchmark-Profil in `profiles/profile_bench.csv`.

# Decode-Phasen: der Decode wartet auf den langsamsten Thread, nicht auf die SSD vom 2026-11-07

**Ergebnis: Lings Decode verbringt 75,9 % der kalten Knotenzeit mit Warten und nur 24,1 % mit Rechnen - aber die nachweisbare SSD-Wartezeit ist davon nur rund ein Zehntel. Die restlichen gut 80 ms je Token entstehen an der Barriere nach der Fault-Phase, weil die kalten Experten-Slabs statisch round-robin auf die acht Threads verteilt werden: der Thread mit den kaltesten Slots wartet, die anderen warten auf ihn. Das erklaert im Nachhinein alle bisherigen Negativbefunde im Decode (RAM-Lock, Async, Cache-Ram, groesserer Hot-Set): sie machen die wartenden Threads schneller, aber sie aendern nicht das Maximum. Der Hebel ist die Verteilung der Fault-Arbeit, nicht die SSD und nicht die Rechenzeit - ein umrissener Codeeingriff in `ggml_fault_expert_slabs`.**

| Decode-Anteil (Differenz Decode-Arm minus Prefill-Arm) | Wert |
|---|---|
| Laeufe (Summe ueber 40 Layer) | 30.600 (je Layer 765) |
| Knotenzeit des kalten MoE-Kerns | 91,72 s, **119,9 ms je Token** |
| davon Rechnen (gate_up + activation + down) | 22,07 s, 28,9 ms je Token, **24,1 %** |
| davon Rest (Fault-Phase, Kopie, Barrieren) | 69,65 s, 91,0 ms je Token, **75,9 %** |
| gemessene Tokenzeit des Decodes | 133,80 ms (der kalte Knoten belegt 89,6 %) |
| nachweisbare SSD-Wartezeit (Touch-Pass, Thread-Summe durch 8) | 81,8 ms je Token, also **10,2 ms je Thread** |

  Die Trennung von Prefill und Decode ueber die Phasensumme: `LLAMA_EXPERT_TIMING=1` akkumuliert ueber den ganzen Serverprozess, und der Prefill-Anteil ist nicht klein (ein Batch mit 61 Tokens waehlt 488 Expert-Slots und trifft damit praktisch alle 512 Experten je Layer). Der Prefill-only-Arm (1 Token Decode) und der Decode-Arm (256 Token je Prompt, drei Prompts) unterscheiden sich deshalb nur um den Decode-Anteil. Beide Arme: gleiche Prompts, Seeds und Ausgabe-SHA, vor jedem Arm beide Caches geleert, `LLAMA_EXPERT_RAM_LOCK_GIB=0` (das agollm-Rezept enthaelt den Lock seit dem 2026-11-07 mit 12 GiB, sonst waere die Basis keine Basis).

- **Die Proportion ist alt, nur die Genauigkeit ist neu.** Der Lauf vom 2026-11-06 (`runs/diag/server.log`, ohne Cache-Leerung) kam auf 138,4 ms kalte Experten je Token, davon 33,6 ms Rechnen und 104,8 ms "Fault-Wait und Barrieren" - 24 % gegen 76 %. Die neue Messung mit Cache-Leerung kommt auf 119,9 / 28,9 / 91,0 ms, also 24,1 % gegen 75,9 %. Zwei unabhaengige Laeufe, dieselbe Proportion: **das Rechnen ist ein Viertel, der Rest drei Viertel.**
- **Der Rest ist nicht die SSD.** Der `fault wait` aus der Fehlerstatistik zaehlt nur den Touch-Pass und summiert ueber alle acht Threads: 81,8 ms je Token, das sind 10,2 ms je Thread im Mittel. Die Knotenzeit braucht aber 91 ms. Die Differenz von rund 80 ms je Token ist **Wartezeit an der Barriere**, nicht Lesezeit. Zum Vergleich: der Prefill-Anteil braucht 9,21 ms je Lauf bei 1,80 ms Rechnen - dort ist der Rest die echte SSD-Zeit (der Prefill liest 74 GiB je Batch).
- **Der Mechanismus ist die statische Verteilung der Fault-Arbeit.** `ggml_fault_expert_slabs` verteilt die Cold-Slabs mit `for (int e = ith; e < n_expert; e += nth)` (`ggml/src/ggml-cpu/ggml-cpu.c:1830`) - runder robin, statisch, ohne Rucksicht auf Last. Je Layer-Lauf gibt es 24,5 Cold-Slots auf acht Threads, also etwa drei je Thread; 21 % davon fehlen im Page-Cache (5,2 kalte Slabs je Layer-Lauf). Landen die drei kalten Slabs eines Threads auf diesem Thread, wartet er dreimal die SSD-Latenz, und alle anderen warten an der nachfolgenden Barriere (`ggml-cpu.c:2550`) auf ihn. Das erklaert, warum die gemessene Wanduhr fast unabhaengig von der Gesamtzahl der fehlenden Slabs ist.
- **Das erklaert die Negativbefunde.** Der RAM-Lock senkte die fehlenden Slabs von 20,95 auf 19,62 % und die Fault-Wait um 6,6 %, brachte aber keine Wanduhr (+1,0 %, innerhalb der Drift). `LLAMA_EXPERT_CPU_ASYNC` brachte -0,4 %, `CACHE_RAM=0` -0,1 %, ein groesserer VRAM-Hot-Set -0,9 %. Alle vier senken oder verschieben Arbeit, aber keine aendert **welcher** Thread am laengsten wartet. Der Prefill dagegen hat keine Barriere ueber die Slots hinweg - dort hilft der RAM-Lock (+15,3 %) sehr wohl, weil er die Bytesmenge senkt, die der einzelne Thread nachladen muss.
- **Der Hebel ist die Verteilung, nicht die Bandbreite.** Zwei Moeglichkeiten, beide in `ggml_fault_expert_slabs`: (a) alle Threads pruefen die Residentz aller Slabs und teilen sich nur die *fehlenden* ueber einen atomaren Index (die Pruefung ist billig, das Nachladen teuer); (b) die fehlenden Slabs nach erwarteter SSD-Latenz sortieren und die schweren zuerst verteilen. Variante (a) ist kleiner und trifft den Punkt direkt. Erwartbar ist der Gewinn dort, wo die kalten Slabs ungleich verteilt sind, also im Decode; im Prefill (5,2 kalte Slabs je Layer ueber 512 Slots, aber 24.000 Slots je Batch) ist die Verteilung bereits glatter und der Hebel entsprechend kleiner.

Messprogramme: `benchmark-results/tensorfold-review-20261106/ling-ab/runs/r7p-prefill-{a,b}/` und `runs/r7d-decode-{a,b}/` (Serverlog mit Phasen je Layer, `summary.json`), `tools/round7b.sh` (Prefill- und Decode-Arm mit Phasen-Profiling), `tools/summarize_phases.py` (Summen und Differenzrechnung). Zwei Feinheiten, die den Lauf gepraegt haben: `LLAMA_EXPERT_TIMING=1` allein schreibt nichts - die Phasenzeilen haengen am STATS-Block (`src/llama-expert-tier.cpp:1240`), und das Profiling selbst kostet rund 7 % (6,66 gegen 6,83 t/s im Mittel), weshalb nur die Verhaeltnisse und nicht die Absolutzeiten zwischen den Armen verglichen werden.

# RAM-Lock und Cache-Ram: die Prefill-Byte-Menge sinkt, der Decode haengt nicht an der SSD vom 2026-11-07

**Ergebnis: der RAM-Lock (`LLAMA_EXPERT_RAM_LOCK_GIB=12`) bringt gepaart +14,7 % Prefill (36,67 gegen 32,04 t/s, Ausgabe-SHA in allen Armen identisch), `LLAMA_ARG_CACHE_RAM=0` bringt weitere +7,8 % (34,49 t/s). Runde 6 hat den Lock skaliert: das Optimum liegt bei 12 GiB (+15,3 % gegen den frischen Basisarm, 6 GiB nur +3,9 %, 18 GiB +13,0 % mit bereits 744,8 MB/s Gereterate), und die Kombination mit `CACHE_RAM=0` bringt nichts zusaetzlich. Beide Hebel greifen an derselben Stelle: sie nehmen dem Page-Cache das RAM, das das 72-GiB-Modell zum Nachladen braucht. Der Decode dagegen haengt weder an der SSD noch am VRAM - dort sind nur 10,9 % der Tokenzeit Fault-Warten, und weder Lock (+1,0 %) noch Async (-0,4 %) noch Cache-Ram (-0,1 %) noch ein groesserer Hot-Set bringen etwas. `LLAMA_EXPERT_TMAX=4096` ist im Prefill schaedlich (-40 %), weil der warme VRAM-Pfad dann fuer 2048 Tokens admitted wird und der Prefill-Compute in ein OOM laeuft. Und die Methode selbst hat einen Fehler, der jede Decode-Messung dieser Maschine bisher verdorben hat: die SSD liefert spaetere Arme schneller, weil sie die zuletzt gelesenen Bloecke aus ihrem eigenen Cache nimmt - ohne Cache-Leerung lag der Basisarm am Ende 33 % schneller als am Anfang.**

| Prefill (5192 Token) | pp t/s | gegen Basis A | gegen Basis B | SSD MB/s | fehlende Slabs | Fault-Wait |
|---|---|---|---|---|---|---|
| Basis A | 32,04 | - | -1,9 % | 830,2 | 67,16 % | 211.272 ms |
| RAM-Lock 12 GiB | **36,67** | **+14,7 %** | **+16,9 %** | 813,7 | **58,35 %** | 192.998 ms |
| TMAX 4096 | 19,22 | -40,0 % | -38,8 % | 916,3 | 23,15 % | 404.362 ms |
| Cache-Ram 0 | 34,49 | +7,8 % | +9,9 % | 883,0 | 66,93 % | 193.369 ms |
| Basis B | 31,42 | - | - | 863,3 | 66,89 % | 202.144 ms |

| Decode (MEAN tg, go/code/essay, 256 Token je Prompt) | tg t/s | gegen Basis A | gegen Basis B | fehlende Slabs | Fault-Wait |
|---|---|---|---|---|---|
| Basis A | 6,92 | - | -1,0 % | 20,95 % | 96.477 ms |
| RAM-Lock 12 GiB | 6,92 | 0,0 % | -1,0 % | 19,91 % | 90.135 ms |
| Async | 6,89 | -0,4 % | -1,4 % | 21,19 % | 95.406 ms |
| Basis B | 6,99 | - | - | 20,92 % | 99.346 ms |

  Vor jedem Arm beide Caches geleert: Page-Cache des Modells per `--evict`, SSD-Cache per 48-GB-O_DIRECT-Schreibvorgang (`tools/flush_drive.sh`). Der Cache-Buster kostet dem Prefill etwa 12 % gegenueber einem Lauf ohne (Runde 4: 36,3 t/s, Runde 5: 32,0 t/s) - die paarweisen Vergleiche bleiben gueltig, die Absolutwerte sind pessimistischer als im Betrieb. Die Drift zwischen den beiden Basisarmen liegt bei -1,9 % (Prefill) und +1,0 % (Decode), beide Effekte liegen deutlich darueber.

**Runde 6 hat den Lock skaliert und die Hebel kombiniert.** Die vier "frischen" Arme (Basis A, Lock 6, Lock 12, Lock 18) liefen alle direkt nach einem Cache-Buster und sind untereinander vergleichbar; der Basisarm B kam nach den Lock-Armen und hatte einen warmen Page-Cache (die gelockten Seiten bleiben nach dem Prozessende im Cache), er ist deshalb als Kontrollarm zu hoch.

| Prefill Runde 6 (5192 Token) | pp t/s | gegen Basis A | gegen Basis B | SSD MB/s | fehlende Slabs | Lock-Zeit |
|---|---|---|---|---|---|---|
| Basis A | 30,70 | - | -5,5 % | 833,8 | 67,25 % | - |
| RAM-Lock 6 GiB | 31,90 | +3,9 % | -1,8 % | 807,8 | 61,51 % | 8,1 s |
| RAM-Lock 12 GiB | **35,40** | **+15,3 %** | **+8,9 %** | 810,9 | 58,53 % | 15,4 s |
| RAM-Lock 18 GiB | 34,70 | +13,0 % | +6,8 % | 744,8 | **53,12 %** | 22,7 s |
| Basis B | 32,50 | +5,9 % | - | 859,4 | 67,65 % | - |
| Lock 12 GiB + Cache-Ram 0 | 35,40 | +15,3 % | +8,9 % | 777,6 | 58,46 % | 15,4 s |

| Decode Runde 6 (MEAN tg, go/code/essay) | tg t/s | gegen Basis A | gegen Basis B | fehlende Slabs |
|---|---|---|---|---|
| Basis A | 7,02 | - | -0,6 % | 20,59 % |
| Cache-Ram 0 | 7,01 | -0,1 % | -0,7 % | 20,89 % |
| RAM-Lock 12 GiB | 7,09 | +1,0 % | +0,4 % | 19,62 % |
| Hot-Set S 16 (geklemmt auf 12) | 6,96 | -0,9 % | -1,4 % | 20,69 % |
| Basis B | 7,06 | +0,6 % | - | 20,86 % |

  Das Optimum liegt bei **12 GiB**: 6 GiB bringt fast nichts (+3,9 %, das liegt in der Drift), 18 GiB liefert zwar die wenigsten fehlenden Slabs (53,12 %), aber die SSD-Rate faellt auf 744,8 MB/s, weil dem Page-Cache nur noch rund 12 GB RAM bleiben. Der Lock ist damit kein "mehr ist besser"-Hebel, sondern ein Gleichgewicht zwischen gesicherten Experten im RAM und Page-Cache fuer den Rest. Die Kombination mit `CACHE_RAM=0` bringt **nichts zusaetzlich** (35,40 wie Lock 12 allein): beide Hebel greifen an derselben Stelle, dem RAM fuer den Page-Cache, und der Lock hat den Vorrang. Im Decode sind beide neutral (Lock +1,0 %, Cache-Ram -0,1 %, Drift +0,6 %) - die im Rezept notierte "-4 %" des RAM-Prompt-Caches ist im Mittel ueber drei Prompts nicht zu sehen, die Einzelwerte streuen (go -0,8 %, code -4,0 %, essay +4,4 %).

- **Der RAM-Lock senkt die Byte-Menge, die vom SSD kommen muss.** Die 12,04 GiB (10833 Slabs, in 16,0 s gelockt) sind vom Page-Cache nicht mehr verdraengbar. Die Folge: 58,35 % statt 67,16 % fehlende Slabs, 192.998 statt 211.272 ms Fault-Wait, 20,5 s weniger Wanduhr. Die SSD-Rate sinkt dabei leicht (813,7 gegen 830,2 MB/s) - es werden weniger Bytes geliefert, aber die verbleibenden kommen schneller durch, weil der Kernel nicht mehr um den Platz der Modellseiten kaempft. **Der Preis: 12 GiB RAM sind dauerhaft nicht verfuegbar**, und die Lock-Zeit faellt einmalig beim Serverstart an (16,0 s). Im Betrieb amortisiert sie sich ueber jeden weiteren Prefill; nebenbei leiden die anderen Modelle desselben Hosts, weil der Swap-Druck steigt. Der Decode zahlt nichts dafuer - dort sind 12 GiB nur 10 Token Material.
- **Der RAM-Prompt-Cache kostet Prefill.** `LLAMA_ARG_CACHE_RAM=8192` (der Wert im agollm-Rezept) reserviert 8 GiB RAM fuer gespeicherte Chats. Bei einem 72-GiB-Modell in 30 GB RAM ist das der Page-Cache, der dem Nachladen fehlt: mit `CACHE_RAM=0` steigt die SSD-Rate von 830,2 auf 883,0 MB/s und die Fault-Wait sinkt von 211.272 auf 193.369 ms, bei **gleicher** Slab-Fehlerrate (66,93 % gegen 67,16 %). Der Mechanismus ist hier also nicht die Byte-Menge, sondern der Speicherdruck: weniger Reclaim, mehr Bandbreite. Das Rezept nennt fuer den Cache-Ram bisher nur die Decode-Seite ("decode -4 %"), der Prefill-Gegenwert ist neu.
- **Der Decode haengt nicht an der SSD, und er haengt auch nicht am VRAM.** 768 Tokens in 111 s sind 144,5 ms je Token, davon 15,7 ms Fault-Warten (10,9 %, Thread-Summe durch 8 Threads). Der Rest ist CPU-Rechnen und Host-RAM-Bandbreite. Die "fehlenden Slabs" sind **Host-RAM-Fehler, keine VRAM-Luecken**: der `mincore`-Test in `ggml-cpu.c:1836` prueft die Residentz im Page-Cache, und der Cold-Kern rechnet direkt aus dem Host-mmap (`ggml-cpu.c:2565`). Der VRAM-Hot-Store (`w_hot`, 1,73 GiB fuer 12 Experten je Layer) wird ausschliesslich von der GPU-Seite gelesen (`src/llama-expert-tier.cpp:2787`), die CPU-Seite bekommt nie VRAM-Gewichte; der PCIe-Verkehr je Token liegt bei rund 6,7 MB (D2H der Router-Ids und Layer-Inputs, H2D des Cold-Ergebnisses, Logits) und damit bei etwa 1 ms. **Ein groesserer VRAM-Hot-Set ist deshalb kein Decode-Hebel**, sondern eine Verlagerung von CPU- auf GPU-Rechenzeit. Daraus folgt: (1) der RAM-Lock senkt die Fault-Wait um 6,6 %, bringt aber keine Wanduhr - die gesparte Wartezeit fliesst in Rechenzeit, (2) `LLAMA_EXPERT_CPU_ASYNC` ist ein No-op, (3) der Decode-Hebel ist die CPU-Rechenzeit der kalten Experten und die Host-RAM-Bandbreite (15,2 GB/s bei 8 Threads gegen rund 1,07 GiB Gewicht je Token), nicht die SSD.
- **Der Decode laeuft ueber MTP-Spec-Decoding.** Je 256 dekodierte Tokens zaehlt der Serverlog 255 Verify-Schritte (151,75 ms je Schritt), der groesste Teil der Tokenzeit steckt also im Verify-Schritt. Dessen Zeit waechst mit dem Kontext (127,46 ms bei 69 Token Prompt, 154,48 ms bei 306 Token Prompt). Das ist bei kuenftigen Decode-Vergleichen zu beachten: die Tokenzeit ist keine konstante, und der Prompt-Anteil liegt bei 136 ms je Token.
- **`LLAMA_EXPERT_TMAX=4096` sprengt den VRAM im Prefill.** `LLAMA_EXPERT_TMAX` (Default 16) sperrt im Prefill drei Dinge: den fusionierten `MOE_COLD`-Pfad (`begin_moe_cold`), den Layer-voraus-Prefetch (`page_prefetch_top_m`) und die Warm-Admission (`warm_admit_from_counts`: peak_count <= tmax). Mit 4096 sind alle drei frei - und der warme Pfad fuer 2048 Tokens passt nicht mehr in den VRAM: `prefill compute OOM (ret = -2); falling back to decode ubatch`. Der Prefill zerfaellt in 64-Token-Stuecke, laeuft mit 19,2 t/s statt 35 (-40 %) und liest dabei nur 23,15 % fehlende Slabs mit einer praktisch leeren Warteschlange (qd 17,6 statt 350). **Der Layer-voraus-Prefetch ist im Prefill ueber TMAX also nicht erreichbar**, ohne den VRAM zu sprengen; dafuer braucht es einen eigenen Grenzwert, der nur den Prefetch freigibt.
- **Huge Pages sind auf dieser Maschine nicht verfuegbar.** THP steht auf `madvise`, aber der Kernel hat kein `CONFIG_READ_ONLY_THP_FOR_FS`: `madvise(MADV_HUGEPAGE)` auf dem Modell-Mapping wird akzeptiert (`VmFlags: ... hg`), erzeugt aber keine Huge Pages (smaps: kein `FileThp`, `AnonHugePages: 0 kB`). Ein Codeeingriff in `src/llama-mmap.cpp` (ein `madvise` mehr) bringt hier also nichts.
- **Der fadvise-Hinweis bringt 27 %, und seine Fenstergroesse ist bereits richtig.** Der Ist-Pfad legt je fehlendem Experten-Slab 128-KiB-Fenster mit `POSIX_FADV_WILLNEED` auf die Datei und faultet danach jede 4-KiB-Seite einzeln (`ggml-cpu.c:1847`). `tools/sweep_fadvise_chunk.sh` misst genau diesen Durchgang (8 Threads, 2 GiB aus der Modelldatei, vor jedem Durchgang die ganze Datei per `fadvise(DONTNEED)` aus dem Page-Cache und der SSD-Cache geleert):

| Fenster des Hinweises | Gesamtzeit | langsamster Thread | Rate |
|---|---|---|---|
| keiner (nur 4-KiB-Faults) | 0,78 s | 0,78 s | 2.615,5 MiB/s |
| 64 KiB | 0,57 s | 0,09 s | 3.574,7 MiB/s |
| **128 KiB (Ist-Pfad)** | **0,57 s** | **0,08 s** | **3.562,0 MiB/s** |
| 256 KiB | 0,86 s | 0,62 s | 2.370,4 MiB/s |
| 512 KiB | 0,75 s | 0,63 s | 2.739,5 MiB/s |
| 1 MiB | 0,75 s | 0,69 s | 2.724,7 MiB/s |

  Der Hinweis ist asynchron, deshalb wartet der langsamste Thread bei 64/128 KiB nur noch 0,08 bis 0,09 s statt 0,78 s: die SSD liefert im Hintergrund, der Rechen-Thread wartet nicht. **Groessere Fenster sind schlechter**, nicht besser (0,75 bis 0,86 s): je groesser der Einzel-Hinweis, desto laenger wartet der eigene Thread auf seinen Anteil, und die Gesamtzeit steigt ueber die 128-KiB-Marke. Der Ist-Pfad liegt mit 128 KiB genau auf dem Optimum - **an der Fenstergroesse ist nichts zu holen.** Die Einzelzahl 82,5 MiB/s aus dem THP-Versuch gilt nur fuer einen Thread und 8 MB (4-KiB-Faults ohne Vorlauf); mit 8 Threads und 2 GiB sind es ohne jeden Hinweis 2.615 MiB/s.
- **Der VRAM begrenzt den Hot-Set, nicht die Messung.** `LLAMA_EXPERT_S=16` wird vom Server abgelehnt: "init: manual S = 16 exceeds free VRAM, clamping to 12" (`src/llama-expert-tier.cpp`, Clamp beim Init). Bei 6 GiB VRAM und 1,73 GiB fuer 12 Experten je Layer sind 16 Slots nicht darstellbar. **Im agollm-Betrieb kostet der 4,7-GiB-GPU-Preload eines anderen Dienstes Ling zusatzliche Hot-Slots** - ein Verkleinern dieses Preloads ist damit ein Decode-Hebel, den man bisher nicht gesehen hat. Der Arm selbst ist ein No-op (gleiche Konfiguration wie die Basis) und dient nur als Driftmessung.
- **Die SSD-Cache-Drift hat jede Decode-Messung dieser Maschine verdorben.** Ohne Cache-Leerung wird ein spaeterer Arm schneller, weil die Platte die zuletzt gelesenen Bloecke aus ihrem eigenen Cache liefert. In Runde 4 lag der Basisarm am Ende bei 7,26 gegen 5,45 t/s am Anfang (+33 %) bei identischer Konfiguration. Deshalb sind die Decode-Zahlen dieser Maschine ohne Cache-Leerung nicht vergleichbar - die Runde-5-Zahlen (6,89 bis 6,99 t/s, Drift +1,0 %) sind die belastbaren.

Messprogramme: `benchmark-results/tensorfold-review-20261106/ling-ab/runs/r5{p,d}-*/` und `runs/r6{p,d}-*/` (Serverlog mit Phasen, `summary.json`, `.disk` mit der SSD-Rate je Sekunde), `tools/round5.sh` und `tools/round6.sh` (Prefill und Decode mit Cache-Leerung vor jedem Arm), `tools/summarize_rounds.py` (Tabelle ueber alle Runden), `tools/flush_drive.sh` (SSD-Cache leeren) - alle Messskripte liegen unter `benchmark-results/tensorfold-review-20261106/ling-ab/tools/` und damit im gitignorierten Messbereich. Allgemein nuetzlich sind die drei Werkzeuge im Repo: `tools/bench_thp_file.c` (THP-Nachweis), `tools/bench_fadvise_chunk.c` (Fenster-Groesse des fadvise-Hinweises), `tools/evict_file.py` (Page-Cache leeren).

# Ling-Prefill-Phasen: der Prefill liest das ganze Modell vom SSD vom 2026-11-07

**Ergebnis: der Prefill haengt noch staerker am SSD als der Decode. Von 166 s Wanduhr fuer 5192 Token (31,3 t/s) entfallen 10,7 s auf die CPU-Rechenzeit der kalten MoE-Knoten (6,5 %, davon nur 2,4 s in den drei gemessenen Phasen) - der Rest ist Warten auf die Platte: 172 GB bei 890 MB/s, mittlere Warteschlange qd 283, 66,8 % der geprueften Experten-Slabs fehlten. `vm.swappiness=0` bringt gepaart +9,7 % Prefill (A/B/A, Ausgabe-SHA in allen Armen identisch). Die Idee aus tandem.cpp - den Mehrspalten-Dot-Product auf beliebige Spalten zu verallgemeinern - zielt am Prefill auf die falsche Stelle: sie greift auf die 6,5 % Rechenanteil, nicht auf die 93 % Wartezeit.**

| Arm | swappiness | Prefill 5192 Token | Wanduhr | CPU-MoE-Knoten | davon Rechnen | SSD | fehlende Slabs |
|---|---|---|---|---|---|---|---|
| Referenz (vorheriger Lauf) | 180 | 31,2 t/s | 166 s | 10,72 s | 2,38 s | 890,9 MB/s | 66,79 % |
| A | 180 | 31,1 t/s | 167 s | 10,54 s | 2,47 s | 865,7 MB/s | 66,77 % |
| B | **0** | **33,8 t/s** | 154 s | 10,90 s | 2,49 s | **928,8 MB/s** | 67,04 % |
| C | 180 | 30,5 t/s | 170 s | 12,78 s | 2,71 s | 840,4 MB/s | 67,28 % |

  Gepaart, Arm-Reihenfolge A/B/A, vor jedem Lauf der Page-Cache des Modells geleert (`--evict`), gleiche Prompts und Seeds, Greedy-Ausgabe per SHA `a8933235e37195a3` in allen vier Laeufen identisch. Die beiden 180-Arme liegen 2 % auseinander (Drift), der 0-Arm liegt **+8,7 %** ueber A und **+10,8 %** ueber C, im Mittel **+9,7 %**. Der Gewinn kommt von der hoeheren Geraeterate (865,7 und 840,4 gegen 928,8 MB/s), nicht von weniger Bytes: die Zahl der fehlenden Slabs ist in allen Armen gleich.

- **Der Prefill liest das Modell von vorn bis hinten.** Der Prompt (5192 Token aus `data/long.txt`, 16000 Zeichen) laeuft in drei CMOE-Batches (2048/2048/1096). Jeder Batch beruehrt praktisch alle 512 Experten je Layer: 32 Experten-Layer (10 bis 41) x 512 x 3,64 MiB = **78,3 GiB** je Batch, theoretisch 235 GiB fuer die drei Batches. Die SSD lieferte 172 GB - der Page-Cache steuerte rund 63 GiB bei, also etwa 27 % Wiederverwendung, der Rest kam von der Platte. Die Rate liegt durchgehend bei 890 bis 1300 MB/s (Maximum 2643 MB/s), die Warteschlange bei qd 200 bis 283 (Maximum 1920), 7707 IOPS. **Die Platte laeuft die ganze Zeit durch.**
- **Die CPU rechnet nur 6,5 % der Prefill-Zeit.** Das Phasen-Profiling (`LLAMA_EXPERT_TIMING=1` plus `LLAMA_EXPERT_STATS=1`) misst je Layer die Wanduhr des kalten MoE-Knotens (`cpu_cold_ms`, enthaelt die Fault-Phase) und die drei Phasen darin: `cpu_gate_up_ms` 1,45 s, `cpu_activation_ms` 0,04 s, `cpu_down_ms` 0,89 s ueber alle Layer und Laeufe. Die restlichen 8,34 s des Knotens sind Kopie, Barrieren und die Teile des Pfads ausserhalb der drei Phasen. Der Decode hat zum Vergleich 33,6 ms Rechenzeit bei 138 ms Tokenzeit (24 %) - **der Prefill ist also noch staerker SSD-gebunden als der Decode**, und die Rechenphase des Decodes liegt zu 76 % im Warten.
- **Der Swap-Sturm ist im Prefill groesser als im Decode.** `tools/vmstat_delta.py` ueber den Lauf: `pgscan_direct` **+11.927.048 Seiten** (46,5 GB direct reclaim, zum Vergleich +2.940.843 im Decode), `pgsteal_direct` +5.498.252 (21 GB), `allocstall_normal` **+103.078** (im Decode +8.540), `pswpout` +194.785 (761 MB), `pswpin` +29.600 (116 MB). Der Kernel verdraengt die Modell-Seiten aus dem Page-Cache, waehrend die SSD sie nachliefern soll - genau der Effekt, den `vm.swappiness=0` im Decode mit +7,4 % ausgeraeumt hat. Im Prefill ist er mit **+9,7 %** groesser, weil dort die Bytesmenge um eine Groessenordnung hoeher ist.
- **Die fehlenden Slabs nehmen zum Ende der Layers hin ab:** Layer 12 bei 96,4 %, Layer 25 bei 79,6 %, Layer 40 bei 51,4 % (heisser gewordener Hot-Set). Ueber alle Layer 78,6 % von 1.371.904 Pruefungen. Der Hot-Set liegt mit S = 12 von 512 Experten je Layer im VRAM (2,13 GB frei von 5,61 GB), der Rest muss je Batch ueber RAM oder SSD kommen.
- **Was das fuer die Hebel bedeutet.** (1) `vm.swappiness=0` ist bereits als `MemorySwapMax=0` in agollm aktiv - die Prefill-Zahl hier (31 t/s bei 180) ist also der Zustand ohne den Hebel. (2) Der Rechenanteil (6,5 %) laesst sich mit dem asynchronen Ueberlapp (`LLAMA_EXPERT_CPU_ASYNC`, im Rezept aus) hinter das Plattenwarten legen - gedeckelt bei etwa 6 %. (3) Der groesste Hebel ist die Byte-Menge: der Page-Cache thrasht ueber 78,3 GiB, weil pro Batch alles gebraucht wird und die RAM 30 GB nur ein Drittel fasst. Der Gegenzug liegt im RAM-Lock (`LLAMA_EXPERT_RAM_LOCK_GIB`, im Rezept 0), der die kalten Experten mit den besten Seed-Scores per `mlock` im RAM haelt, statt sie zwischen den Batches zu verdraengigen - der naechste Messkandidat. (4) **Die Mehrspalten-Optimierung aus tandem.cpp ist fuer den Prefill tot:** der Decode hat je Experten-Slot genau eine Spalte (kein Amortisationsfaktor), und im Prefill ist der Rechenanteil nur 6,5 % - selbst eine Halbierung der Dekodierkosten braeuchte 3 %.

Messprogramme: `benchmark-results/tensorfold-review-20261106/ling-ab/runs/prefill-{timing-1,sw180-a,sw0-b,sw180-c}/` (Serverlog mit Phasen, `summary.json`, `.disk` mit der SSD-Rate je Sekunde), `benchmark-results/tensorfold-review-20261106/ling-ab/tools/prefill_phases.sh` und `tools/prefill_ab.sh` (Prefill-Lauf mit Phasen-Profiling, vmstat-Differenz und SSD-Statistik je Lauf, A/B/A ueber `vm.swappiness`).

# Integration der Sieger in agollm vom 2026-11-06

**Ergebnis: die drei belegten Sieger der Runde vom 2026-11-06 sind in agollm aktiv - Swap-Limit in der Service-Unit, `posix_fadvise` im Ling-Rezept, MMQ-Kachel J_MAX 128 in den vendierten CUDA-Libs. Der private Experten-Puffer mit `pread` (die erste Wahl des Auftrags) und der Layer-voraus-Prefetch bleiben draussen: der Puffer ist ein Nettoverlust, der Prefetch liest 40 % mehr Bytes, ohne die Wanduhr zu gewinnen.** Verifiziert nach dem Neustart: Dienst `active`, `MemorySwapMax=0`, `MemorySwapCurrent=0`, `LimitMEMLOCK=infinity`, Router `/health` HTTP 200, VRAM 4706 MiB vom GPU-Preload, Ling mit dem neuen Rezept 7,65 t/s auf "go" bei unveraenderter Ausgabe (SHA `ed287f50e17fa16b`).

| Hebel | Wo in agollm | Wirkung | Siege |
|---|---|---|---|
| `MemorySwapMax=0` | `scripts/agollm.service` (+ installierte Unit) | Decode +7,41 % | 2/2 |
| `LLAMA_EXPERT_FADVISE=1` | `config/llama/ling-3-flash.yaml` | Decode +3,73 % | 2/2 |
| MMQ `GGML_CUDA_TURING_MMQ_J_MAX=128` | `workers/llama/libggml-cuda.so.0` | Prefill +7,1 % (Q4_K), +10,1 % (Q8_0) | 2/2 |

- **Das Swap-Limit ist das systemd-Aequivalent von `vm.swappiness=0`.** Es wirkt auf den ganzen agollm-Dienst (auch whisper, TTS, kiwix). Rueckweg: eine Zeile in der Unit entfernen. Risiko: ein Modell, das den RAM wirklich uebersteigt, trifft dann einen OOM statt auf Swap.
- **`LimitMEMLOCK=infinity` kam mit.** Die Zeile stand bisher nur in der installierten Unit; ohne sie bricht ein frisches Install den mlock des LFM2.5-24B (ein 14-GB-Puffer am Standardlimit von 8 MB). Sie ist jetzt im Unit-Template `scripts/agollm.service` mitgeschrieben.
- **Der Rezept-Schalter bleibt ein Env-Schalter.** `LLAMA_EXPERT_FADVISE=1` steht nur im Ling-Rezept, weil nur Ling seine Experten von der SSD streamt. `LLAMA_EXPERT_PAGE_PREFETCH` bleibt Default aus.
- **Die Libs wurden gezielt kopiert, nicht ueber `vendor-binaries.sh`.** Geaendert sind `libggml-cpu.so.0` (neuer Export `ggml_set_moe_file_resolver`, fadvise-Fault-Pfad), `libggml-cuda.so.0` (MMQ J_MAX 128) und `libllama.so.0` (Resolver im Tier-Modul); `libggml.so.0`, `libllama-common.so.0`, `libllama-server-impl.so` und `llama-server` waren SHA-identisch und blieben unberuehrt. `vendor-binaries.sh` ueberschreibt `workers/llama` vollstaendig und haette den aufgebauten Stand samt ORIGIN-Historie plattiert. Backup mit den drei vorherigen Libs: `~/src/agollm/runtime/llama-build-before-fadvise-mmq-tile-20261106T225816Z/`, ORIGIN.txt-Eintrag `fadvise-mmq-tile=20261106T225816Z` (Fork-HEAD `6ad6cf87b45e4cdb25ab48b0613843068084cfd2` plus uncommittete Aenderungen).
- **Was nicht integriert wurde und warum.** Der private Experten-Puffer mit `pread` kostet 78 ms Kopie je Token (1,19 GB Gewicht je Token bei 15,2 GB/s RAM-Bandbreite) und waere damit ein Nettoverlust; `posix_fadvise` auf die Modelldatei erreicht denselben Page-Cache-Effekt ohne Kopie. Der Layer-voraus-Prefetch fuellt die SSD-Warteschlange dreifach, liest aber 40 % mehr Bytes; die Wanduhr folgt nicht (+14,9 % / +0,3 %, Runde 1 gegen Runde 2 widersprechen sich).

Messprogramme: `benchmark-results/tensorfold-review-20261106/ling-ab/`, `benchmark-results/mmq-tile-sweep/`. Integration: `~/src/agollm/README.md` (Abschnitt "Decode-Hebel vom 2026-11-06"), `~/src/agollm/workers/llama/ORIGIN.txt`.

# Ling-3.0-flash, zweite Runde vom 2026-11-06: der Decode verliert an der Speicherverwaltung, nicht an der SSD

**Ergebnis: Lings Decode wartet nicht an der Grenze der SSD, sondern im Swap des Kernels. `vm.swappiness=0` bringt 7,4 % (gepaart, 2/2 Runden), `posix_fadvise` statt `madvise` im Fault-Pfad bringt 3,7 % (2/2 Runden). Der Layer-voraus-Prefetch fuellt die SSD-Warteschlange dreifach (Leserate 788 auf 1100 MB/s, fehlende Slabs 21 auf 7 %), liest aber 40 % mehr Bytes und bringt deshalb keine gesicherte Wanduhrzeit. Der private Experten-Puffer mit `pread` - die erste Wahl - ist ein Nettoverlust: die Kopie der Gewichte kostet 78 ms je Token, mehr als die halbe Tokenzeit.** Die SSD-Rate bleibt in den A/B-Laeufen bei rund 790 MB/s; sie ist nicht die Grenze. Die Grenze ist die Reihenfolge aus Hinweis und Zugriff (Warteschlange leer, wenn das Geraet arbeiten soll) und der Speicherdruck des Page-Cache (72-GiB-Modell in 32 GB RAM).

- **Der Swap ist der teuerste Posten im Decode.** `tools/vmstat_delta.py` misst die Kernel-Zaehler ueber einen Lauf (128 Token, ein Prompt): `pgscan_direct` **+2.940.843 Seiten** (11,5 GB direct reclaim), `pgsteal_direct` +910.436 (3,5 GB), `allocstall_normal` **+8.540**, `allocstall_movable` +8.605, `pswpout` +167.628 (654 MB), `pswpin` +11.102. Der gleiche Zugriff im Mikro-Benchmark (`tools/bench_fault_interleave.py`): null Reclaim, keine Stalls, kein Swap. `vm.swappiness` stand auf **180** (Maximum 200): der Kernel tauscht die anonymen Seiten des Servers aus, statt die sauberen Dateiseiten des Modells zu reclaimed. Gepaart, zwei Runden, Arm-Reihenfolge in Runde 2 umgekehrt, gleiche Prompts und Seeds, Greedy-Ausgabe per SHA in allen vier Armen identisch:

| Arm | Runde 1 | Runde 2 | Mittel | Siege |
|---|---|---|---|---|
| `vm.swappiness=0` | +8,47 % | +6,35 % | **+7,41 %** | 2/2 |

  6,85 und 6,96 t/s bei 180 gegen 7,43 und 7,40 t/s bei 0. Der Arm mit `swappiness=0` liest **mehr** von der SSD (22,2 % und 21,8 % fehlende Slabs gegen 18,5 % und 20,3 %) und wartet laenger (93,9 s und 88,3 s Fault-Wait gegen 69,1 s und 86,5 s) - und ist trotzdem schneller: der Swap-Rauschen kostet mehr als die zusaetzlichen Bytes. Fuer den Betrieb ist das eine Zeile in der Service-Unit (`MemorySwapMax=0`), nicht im Code.
- **`posix_fadvise` statt `madvise` im Fault-Pfad: +3,7 %.** Neuer Pfad hinter `LLAMA_EXPERT_FADVISE=1`: `ggml/src/ggml-cpu/ggml-cpu.c:1847` loest die Adresse ueber einen vom Tier-Modul installierten Resolver (`src/llama-expert-tier.cpp`, `ggml_set_moe_file_resolver`) auf und legt die 128-kB-Fenster mit `posix_fadvise(WILLNEED)` auf die Modelldatei, statt sie nur im Mapping zu markieren. Der Resolver trifft die Datei in 802.560 von 758.240 Aufrufen (die beiden Zaehler werden an verschiedenen Stellen im Mutex erhoeht, die Summe ist deshalb nicht exakt). Gepaart, zwei Runden, umgekehrte Reihenfolge, SHA in allen vier Armen identisch:

| Arm | Runde 1 | Runde 2 | Mittel | Siege |
|---|---|---|---|---|
| `LLAMA_EXPERT_FADVISE=1` | +4,22 % | +3,23 % | **+3,73 %** | 2/2 |

  6,46 und 6,81 t/s gegen 6,74 und 7,03 t/s. Die **SSD-Rate bleibt dabei gleich** (752-784 MB/s in allen vier Laeufen, 84-89 KiB mittlere Request-Groesse, qd 5,4-7,9): der Gewinn ist eine kuerzere Wartezeit, keine hoehere Bandbreite.
- **Der Hinweis vor dem Zugriff fuellt die Warteschlange - die Wanduhr folgt nicht.** `LLAMA_EXPERT_PAGE_PREFETCH=8` legt die vorhergesagten Experten der naechsten Layer mit `posix_fadvise` auf die Modelldatei, waehrend die aktuelle Layer rechnet (`src/models/bailingmoe3.cpp:420`; der Prefetch benutzte bisher `madvise`, jetzt `prefetch_slab` in `src/llama-expert-tier.cpp`). Der Mechanismus ist eindeutig messbar, die Zeit nicht:

| Groesse | `LLAMA_EXPERT_FADVISE=1` | `+ LLAMA_EXPERT_PAGE_PREFETCH=8` |
|---|---|---|
| MEAN tg (Runde 1 / Runde 2) | 6,52 / 7,15 t/s | **7,49 / 7,17 t/s** |
| Leserate der SSD | 788 / 806 MB/s | **1100 / 1120 MB/s** |
| Warteschlange (qd) | 6,8 / 6,2 | **18,5 / 20,2** |
| fehlende Slabs | 21,3 / 19,5 % | **7,2 / 7,7 %** |
| Fault-Wait (Thread-Summe) | 95,3 / 75,0 s | **40,1 / 43,5 s** |
| Bytes von der SSD | 130,8 / 124,2 GB | 173,7 / 180,4 GB |

  Gepaart, zwei Runden, umgekehrte Reihenfolge, SHA in allen vier Armen identisch: Runde 1 **+14,9 %**, Runde 2 **+0,3 %** (Mittel +7,6 %, 2/2 Siege, aber die Runden widersprechen sich). Der Grund steht in derselben Tabelle: der Prefetch liest **40 % mehr Bytes** (die Vorhersage hat nur 78 % Recall bei 8 Vorhersagen), und die gesparte Wartezeit wird als Geraetezeit ausgegeben. Der Prefetch bleibt aus, bis die Vorhersage treffgenauer ist oder der Overhead sinkt - die Stellschraube ist `top_m` (4, 8, 16), nicht der Mechanismus.
- **Die Grenze ist die Reihenfolge, nicht die Request-Groesse.** `tools/bench_fault_interleave.py` baut den Ist-Pfad nach (8 Threads, 384 verstreute 1-MiB-Bloecke, Span 8 GiB): **interleave** (Hinweis und Zugriff je Block, so wie der Code heute arbeitet) **916 MB/s**, **batched** (alle Hinweise, dann alle Zugriffe) **2048 MB/s**, **fadvise** (Hinweis und Zugriff je Block, aber ueber die Datei) **2974 MB/s**, **pread** 2993 MB/s. Die Request-Groesse ist nicht die Grenze: `tools/measure_nvme_random.py` mit 8 Threads und verstreuten Bloecken liefert 2152 MB/s bei 64 KiB, 2825 bei 128 KiB, 2300 bei 256 KiB, 2888 bei 1 MiB. Der Auftrag muss **vor** dem Zugriff stehen, sonst ist die Warteschlange leer, wenn das Geraet arbeiten soll.
- **Der private Experten-Puffer mit `pread` ist ein Nettoverlust - die erste Wahl des Auftrags ist damit widerlegt.** `tools/measure_ram_bandwidth.c` (gcc -O2 -pthread) misst die Kopierbandbreite des RAM: **10,3 GB/s** mit einem Thread, 11,9 mit zwei, 13,1 mit vier, **15,2 GB/s** mit acht. Lings Decode beruehrt je Token 40 Layer x 8 Experten x 3,64 MiB = **1,19 GB** Gewichte. Die Kopie in einen privaten Puffer kostet damit 1190/15,2 = **78 ms je Token**, also 57 % der heutigen Tokenzeit (138 ms), bevor der schnellere SSD-Zugriff ueberhaupt wirken kann. Der theoretische Gewinn der Platte (Device-Zeit 140 ms auf 36 ms) wird von der Kopie mehr als aufgezehrt; ein echter Gewinn ist nur mit einem privaten Puffer *und* perfekt ueberlappter Kopie zu erwarten, also mit einem sehr grossen Eingriff in den Matmul-Pfad. Die Kopie ohne Puffer - `posix_fadvise` auf die Modelldatei - bringt denselben Page-Cache-Effekt ohne Kopie und kostet nichts; deshalb ist `posix_fadvise` der Weg, nicht `pread`.

Messprogramme: `benchmark-results/tensorfold-review-20261106/ling-ab/` (`tools/ab_disk.sh` mit SSD-Statistik je Lauf, `tools/ab_sysctl.sh` mit System-Schalter je Arm, `tools/summarize_disk.py`, `tools/run.sh`), `benchmark-results/tensorfold-review-20261106/ling-ab/runs/{base-1,fadv-1,fadv-2,base-2,sw180-1,sw0-1,sw0-2,sw180-2}/`. Werkzeuge: `tools/bench_fault_interleave.py`, `tools/vmstat_delta.py`, `tools/measure_ram_bandwidth.c`, `tools/summarize_disk.py`.

# MMQ-Kachel auf Turing: 128 Spalten statt 64 bringen 7-10 % Prefill vom 2026-11-06

**Ergebnis: der quantisierte Matmul - 71,9 % der Prefill-Kernelzeit - war auf der 1660 Ti nicht optimal konfiguriert. Eine Kachel mit 128 statt 64 Spalten bringt 7,1 % (Q4_K) und 10,1 % (Q8_0) Prefill, ohne die Ausgabe zu aendern (SHA `71f5cc0f7ad629fb` bei J=64 und J=128). Mehr Zeilen je Kachel (I=128) kostet dagegen 22 %.** Der Build nutzt `GGML_CUDA_TURING_MMQ_DP4A=ON` (DP4A-MMQ statt MMA-Datenlayout auf sm_75); die Kachelkonfiguration kam aus der Pascal-Tabelle (`ggml/src/ggml-cuda/mmq-config-pascal.cuh`: I=64, J bis 64, ohne Stream-K). Neu ist `ggml/src/ggml-cuda/mmq-config-turing.cuh` mit den drei Compile-Time-Knobs `GGML_CUDA_TURING_MMQ_{I,J_MAX,STREAM_K}`, eingebunden in `ggml/src/ggml-cuda/mmq.cuh:234` und verwendet in der Host-Auswahl (`:258`) wie im Kernel (`:279`). `tools/mmq_tile_sweep.sh` schreibt die Werte um, baut neu und misst mit llama-bench (Prefill 4096 Tokens, `-r 3`, beide Modelle voll auf der GPU):

| Konfiguration | MiniCPM5-2B (D128, Q4_K_M) | Intern-Decision-2B (D256, Q8_0) |
|---|---|---|
| I=64, J=64 (Pascal-Tabelle, bisher) | 1295,9 / 1292,7 t/s | 1986,2 / 1981,5 t/s |
| I=128, J=64 | 1010,3 t/s (-22,0 %) | 2057,3 t/s (+3,6 %) |
| **I=64, J=128** | **1385,2 / 1387,5 t/s (+7,1 %)** | **2184,0 / 2184,7 t/s (+10,1 %)** |
| I=64, J=128, Stream-K | 1378,5 t/s (+6,5 %) | 2261,6 t/s (+14,0 %) |
| I=128, J=64, Stream-K | 1067,2 t/s (-17,7 %) | 2112,4 t/s (+6,4 %) |

  Die erste und die letzte Zeile jeder Spalte sind derselbe Aufbau (Baseline am Anfang und Ende der Runde): der Drift liegt bei 0,25 %, die Messung ist stabil. Decode bleibt unveraendert (134,9-135,1 t/s und 108,5-108,9 t/s), der Knopf beruehrt nur den Prefill-Pfad. **Warum J=128 hilft:** die Kachel laedt das Gewichts-Band einmal fuer J Spalten, eine groessere Kachel liest die Gewichte also halb so oft - der Prefill ist bandbreiten- und nicht rechengebunden. **Warum I=128 schadet:** das x-Band der Kachel verdoppelt sich, der Block belegt doppelt so viel Shared Memory und es passt nur ein Block je SM statt zwei - die Latenzverdeckung geht verloren. **Stream-K** ist typabhaengig (+3,6 % bei Q8_0, -0,5 % bei Q4_K) und bleibt deshalb aus. Der Default ist jetzt `J_MAX=128`; `GGML_CUDA_TURING_MMQ_J_MAX=64` stellt die alte Kachel wieder her.

Messprogramme: `benchmark-results/mmq-tile-sweep/{mmq,mmq2}/` (Log je Build und Modell). Werkzeuge: `tools/mmq_tile_sweep.sh`, `tools/gpu_output_check.sh` (Ausgabe-SHA eines Builds gegen einen anderen).

# Ling-3.0-flash: SSD-Pfad, Phasen-Timing und CPU-Knops; FA-Tile-Sweep D128/D256 vom 2026-11-06

**Ergebnis: Lings Decode ist zu drei Vierteln SSD-Wartezeit, nicht Rechenzeit - und die Platte kann mit Lings Zugriffsmuster rund 3 GB/s, waehrend der Fault-Pfad daraus 1,4-1,75 GB/s holt und in situ 0,85 GB/s ankommen.** Die vier nie dokumentierten CPU-Knobs bringen keine Zeit (16 Threads kosten 51 %). Auf der GPU-Seite ist die FA-Kachel fuer Kopfgroesse 128 und 256 bereits optimal, der FA-Kern ist im Prefill nur 12,6 % der Kernelzeit. Die alte Notiz "die SSD kann 0,9-1,2 GB/s, das ist ihre Grenze" ist damit widerlegt: gemessen wurde die **Wiederverwendung** des Page-Cache, nicht die Platte. Details in `TENSORFOLD_REVIEW.md` Abschnitt 10.

- **Phasen-Timing: die kalten Experten sind die Tokenzeit, und sie warten.** `LLAMA_EXPERT_STATS=1` + `LLAMA_EXPERT_TIMING=1` (`runs/diag/server.log`, 40 Layer, 836 Laeufe je Layer) liefert je Layer `cpu_cold_ms`, `cpu_gate_up_ms`, `cpu_activation_ms`, `cpu_down_ms`. Je Token ueber 40 Layer: **138,4 ms** kalte Experten, davon **33,6 ms Rechnen** (Gate/Up + Aktivierung + Down) und **104,8 ms Fault-Wait und Barrieren**. Die gemessene Tokenzeit liegt bei 136 ms. Der Anteil der fehlenden Slabs betraegt 19,8 % (162.372 von 818.958 Pruefungen), die Fault-Wartezeit 84,3 s (Thread-Summe).
- **Die SSD kann das Muster dreimal so schnell, wie der Pfad es abholt.** `tools/measure_nvme_random.py` liest verstreute 1-MiB-Bloecke (so liegen Lings Experten: 1,05 MiB gate/up, 1,54 MiB down je Expert und Layer) mit leerem Page-Cache (`posix_fadvise(DONTNEED)`): 887 MB/s mit einem Thread, **2948 MB/s mit 8**, 3304 mit 16, 3390 mit 32. Die fruehere Notiz "zufaellig gelesen nur 0,9-1,0 GB/s, schon ab QD 4" galt fuer 4-KiB-Reads, nicht fuer 1-MiB-Bloecke.
- **Die Grenze ist der Mechanismus, nicht die Platte.** `tools/bench_fault_random.py` baut den Ist-Pfad nach: madvise mit 128-kB-Fenstern plus Touch (der Code, `ggml/src/ggml-cpu/ggml-cpu.c:1779`) kommt auf 1750 MB/s, madvise mit 1-MiB-Fenstern auf 732 MB/s (der Kernel liest je Aufruf nur ein Readahead-Fenster), **`pread` in einen privaten Puffer auf 2984 MB/s** (8 Threads). In situ liefert Ling 0,73-0,85 GB/s bei ~8300 IOPS und ~88 kB mittlerer Request-Groesse - also ein Drittel der Faehigkeit des eigenen Mechanismus. Ursache: der Fault-Pfad arbeitet streng seriell, erst alle Faultholen dann rechnen; die SSD steht waehrend der Rechenphase leer.
- **Die Fenstergroesse 128 kB ist richtig eingestellt.** `tools/bench_fault_chunks.py` (8 Threads, verstreute Bloecke): 32 kB 981 MB/s, 64 kB 1330, **128 kB 1426**, 256 kB 580, 512 kB 543, 1 MiB 653. Jede Aenderung an `const uintptr_t chunk = 128 * 1024;` waere eine Verschlechterung.
- **Die vier CPU-Knobs bringen keine Zeit.** Gepaart, zwei Runden, Arm-Reihenfolge in Runde 2 umgekehrt, gleiche Prompts und Seeds, Greedy-Ausgabe per SHA in allen Armen identisch (Korrektheit neutral). `LLAMA_EXPERT_CPU_REUSE_ROWS` und `LLAMA_EXPERT_CPU_MULTI_ROW` sind im Decode No-ops und wurden nicht weiter verfolgt: im Decode hat jeder Expert-Slot genau eine Spalte, die Zeilen-Wiederverwendung greift erst ab zwei Spalten, also erst im Prefill.

| Arm | Runde 1 | Runde 2 | Mittel | Siege |
|---|---|---|---|---|
| `LLAMA_EXPERT_CPU_ACT_PARALLEL=1` | -3,03 % | -1,05 % | **-2,04 %** | 0/2 |
| `LLAMA_EXPERT_CPU_DOWN_PREFETCH=4` | +0,09 % | +0,04 % | **+0,06 %** | 2/2 |
| `LLAMA_ARG_THREADS=16` + `LLAMA_ARG_THREADS_BATCH=16` | -53,71 % | -48,26 % | **-50,98 %** | 0/2 |

  `ACT_PARALLEL` senkt die Fault-Wartezeit zwar (99,3 s und 94,1 s gegen 123,7 s und 92,8 s der Basis), die Wanduhr bewegt sich aber nicht - die Wartezeit wandert nur in die Rechenphase. `DOWN_PREFETCH=4` ist mit +0,06 % Rauschen (2/2 Siege, aber 0,04-0,09 % sind keine Zeit). **`LLAMA_ARG_THREADS=16` kostet die Haelfte**: 8 physische Kerne mit SMT, der Prefill faellt von ~8 auf 4,3 t/s, und die Zahl der fehlenden Slabs steigt (21,1 % und 20,6 % gegen 24,4 % und 22,0 %). Das Rezept setzt `LLAMA_ARG_THREADS=8` bereits auf die Zahl der physischen Kerne; SMT verdoppelt die Faehthoehe und halbiert den Durchsatz je Thread.
- **GPU: die FA-Kachel fuer D128 und D256 ist auf der 1660 Ti bereits optimal.** Der FA-Tile-Kern nimmt 32 Query-Spalten je Block, sobald mehr als `16/ncols2` Spalten anliegen - das ist der Prefill-Pfad (`ggml/src/ggml-cuda/fattn-tile.cuh:27-86`, Zeile `ncols=32`; der D64-Knopf wirkt aus demselben Grund nur auf den Vision-Encoder). Neu hinter Compile-Time-Makros `GGML_CUDA_FATTN_TILE_D{128,256}_{NTHREADS,NBATCH_FA,NBATCH_K}` (Default = Upstream). `tools/fa_tile_sweep.sh`, Prefill 4096 Tokens, `-r 3`:

| Konfiguration | MiniCPM5-2B (D128, gqa 8) | Intern-Decision-2B (D256, gqa 4) |
|---|---|---|
| 256 Threads (Upstream) | **1300,3 t/s** | **1994,6 t/s** |
| 128 Threads | 1173,5 t/s (-9,8 %) | 1936,0 t/s (-2,9 %) |
| 512 Threads | 1247,6 t/s (-4,1 %) | 1975,3 t/s (-1,0 %) |

Decode bleibt in allen drei Konfigurationen unveraendert (135,4 / 135,6 / 135,2 t/s), wie erwartet - der Knopf beruehrt nur die `ncols=32`-Zeile. `nbatch_K=128` ist fuer D256 nicht baubar (59.392 Bytes Shared Memory ueber dem sm_75-Limit von 49.152).
- **FA ist im Prefill eine Nebenrolle.** `ncu --metrics gpu__time_duration.sum` (als root, `nsys` hat keinen Importer) auf MiniCPM5-2B mit 1024 Prefill-Tokens: `mul_mat_q` 71,9 %, `flash_attn_tile` 12,6 %, `mul_mat_vec_q` 6,7 %, Rest 8,8 %. Der Prefill wird vom quantisierten Matmul dominiert; die FA-Kachel kann daran nur die 12,6 % verschieben.

Messprogramme: `benchmark-results/tensorfold-review-20261106/ling-ab/` (`tools/confirm2.sh` mit umgekehrter Arm-Reihenfolge, `tools/summarize_paired.py`, `tools/run.sh`), `benchmark-results/fa-tile-sweep/{baseline,d128t128-d256t128,d128t512-d256t512}/`, `benchmark-results/gpu-bench/ncu-d128.csv`. Werkzeuge: `tools/measure_nvme.py`, `tools/measure_nvme_random.py`, `tools/bench_fault_io.py`, `tools/bench_fault_random.py`, `tools/bench_fault_chunks.py`, `tools/gguf_tensor_info.py`, `tools/bench_gpu.sh`, `tools/fa_tile_sweep.sh`.

# TensorFold-Konzepte: getestet und gemessen vom 2026-11-06

**Ergebnis: Von den vier uebernommenen TensorFold-Ideen ist keine ein Gewinn. Zwei sind widerlegt, eine hat auf dieser Maschine keinen Effekt, eine funktioniert mechanisch, bringt aber keine Zeit.** Die Analyse (`TENSORFOLD_REVIEW.md`) wurde gegen den Fork geprueft statt geglaubt: der angebliche "Bug im Vulkan-Backend" existiert nicht (B1), die CLOCK-Eviction ist zu schwach (B4), die FA-Kachelbreite hat nur bei GQA-Rate > 8 Luft - die kein lokales Modell GPU-gebunden trifft (B2). Der Page-Prefetch fuer Ling senkt die Zahl der Page-Faults um ein Drittel bis zur Haelfte, die Wanduhr bewegt sich nicht, weil die SSD bei 0,9-1,2 GB/s bandbreiten- und nicht latenzgebunden ist (B3). Gemessen wurde A/B/A/B ohne Cache-Leerung zwischen den Laeufen, gleiche Prompts und Seeds, Greedy-Ausgabe per SHA verglichen. `agollm` war gestoppt (`systemctl stop agollm.service`, VRAM 1 MiB).

- **B1 - Vulkan-Debug-Ausgaben: widerlegt, nichts geaendert.** Die 164 `std::cerr` in `ggml/src/ggml-vulkan/ggml-vulkan.cpp` sind **Argumente des `VK_LOG_DEBUG`-Makros**, keine eigenen Aufrufe (Klammerbilanz laeuft ueber vier Zeilen von +1 auf -1). Ohne `-DGGML_VULKAN_DEBUG` ist der Block `((void) 0)`: Praeprozessor-Output ohne Format-Strings, Binary ohne Format-Strings (0 Treffer), Baseline-Bench ueber Vulkan mit 0 Debug-Zeilen. Die urspruengliche Schaetzung (24-66 ms/Token, 18-50 % der Vega-Tokenzeit) ist hinfaellig.
- **B2 - FA-Arbeitsaufteilung nach KV-Laenge: Mechanik geklaert, kein lokaler Effekt.** `ncols2` im FA-MMA-Kernel ist die Zahl der Query-Koepfe, die sich einen KV-Kopf teilen (`ggml/src/ggml-cuda/fattn-mma-f16.cuh:1224`); das K/V wird `gqa_ratio/ncols2` Mal gelesen. Upstream decelt die Kachel bei `min(gqa_ratio, 8)` (`fattn.cu:163-179`), im MLA-Pfad (DKQ=576) bei 16 (`:304-307`) - ein Hebel gibt es nur bei `gqa_ratio > 8` bzw. > 16. Ein Scan aller GGUF-Header im lokalen Zoo (`tools/gguf_attn_scan.py`) zeigt: nur Ling-3.0-flash hat GQA-Rate 32 (MLA, 7 Vollattention-Layer), alle anderen liegen auf dem Deckel (Qwen3.6-35B-A3B 8, Hy-MT2-30B 8, MiniCPM5-2B 8, Qwen3-1.7B 2). Ling laeuft aber SSD-gebunden (GPU 4-7 % Auslastung, 5514 MiB Hot-Set), dort ist der FA-Kernel kein Engpass. Implementiert hinter `GGML_CUDA_FA_NCOLS2` (0 = auto, 8 = aus, 16/32 = erzwingen) und `GGML_CUDA_FA_KV_WIDE_THRESHOLD` (Default 16384), Default-Verhalten unveraendert; Prefill-Sweep Qwen3-1.7B: 903,9 / 907,8 / 905,0 t/s fuer auto/16/8 (alle innerhalb 0,4 %). Fuenf neue FA-Instanzen fuer DKQ=128 (Generator `generate_cu_files.py`).
- **B3 - bailingmoe3 (Ling) an Lookahead + Page-Prefetch: umgesetzt, kein Zeitgewinn.** `src/models/bailingmoe3.cpp` hatte keine Verdrahtung; jetzt sind Lookahead-Praediktor und Page-Prefetch drin, nach dem Muster von `kolibri1.cpp`. Lings Router ist **gruppiert** (512 Experten in 8 Gruppen, Top-2 je Gruppe, Top-4 Gruppen, Top-8 Experten) - der Praediktor bildet die Gruppenauswahl exakt nach, ein globales Top-k naeme Experten aus verworfenen Gruppen. Der Trace zeigt, dass die Vorhersage traegt: 75,2 % Top-1-Treffer, 77,9 % Recall bei 8 Vorhersagen (Referenz Qwen3.6-35B-A3B: 73,3 % / 86,1 %). Der Prefetch senkt die fehlenden Page-Faults **in jeder Runde** von 32,9/38,1/32,9 % auf 21,9/21,1/21,6 % und die Fault-Wait im warmen Lauf von 751 s auf 382 s. Die **Wanduhr bleibt aber stehen**: gepaart je Runde -4,0 %, +2,8 %, +0,8 % gegen die Basislinie (im Mittel -0,2 %), auf dem langen Prompt in zwei von drei Runden schlechter (4,45 / 5,21 / 5,64 gegen 5,59 / 5,44 / 5,78 t/s). Grund: Ling liest mit 0,9-1,2 GB/s von der SSD. Ein Prefetch holt dieselben Bytes frueher, er erzeugt keine zusaetzliche Bandbreite. (Die Deutung "das ist die Grenze der Platte" ist durch die Messung vom 2026-11-06 widerlegt: die Platte schafft mit Lings Zugriffsmuster rund 3 GB/s, siehe der Eintrag oben und `TENSORFOLD_REVIEW.md` Abschnitt 10. Der Prefetch scheitert nicht an der Bandbreite, sondern daran, dass der Fault-Pfad mit Rechnung und Lesen strikt abwechselt.) Der Schalter `LLAMA_EXPERT_PAGE_PREFETCH` bleibt aus. Drei Runden, Runde 3 in umgekehrter Arm-Reihenfolge (die Rundenvarianz von 5,75 bis 6,42 t/s ist groesser als jeder Armunterschied); Greedy-Ausgabe per SHA in allen Armen identisch.
- **B4 - CLOCK-Eviction: simuliert, zu schwach, nicht implementiert.** `tools/simulate_expert_clock_cache.py` rechnet CLOCK (nach `zig/src/core/fsr/cache.zig:126-148`) ueber den Lookahead-Trace (Qwen3.6-35B-A3B, 40 Layer, 256 Experten, top-8, 4953 Records) gegen LRU: pro Layer -0,4 bis -2,2 %, global -1,6 bis -5,3 % (bester Fall 9632 -> 9122 Misses). TensorFold nennt 11 % weniger Disk und 8 % weniger Zeit - weniger als die Haelfte, und ohne Implementierungsaufwand in `llama-expert-tier.cpp` nicht zu holen.

Messprogramme: `benchmark-results/tensorfold-review-20261106/` (`ling-ab/` mit `tools/abn.sh`, `round.sh`, `trace.sh`, `summarize.py`, `mbench.py`, `run.sh`; `fa-tile-sweep/`; `fa-longkv-server/`), Werkzeuge `tools/gguf_attn_scan.py`, `tools/gguf_attn_config.py`, `tools/simulate_expert_clock_cache.py`, `tools/bench_fa_longkv.py`.

# Mage-VL-Cowork: Bildzeit vom 2026-11-02

Mage-VL-Cowork 4B (Q4_K_M, Q8_0-mmproj, Projektor `magevl` aus PR 26796 portiert). Bildzeit = Encode + Prefill der Bild-Token bei gecachtem System-Prompt, 1920x1080:

| | GTX 1660 Ti | Vega 7 |
|---|---:|---:|
| vorher | 5,97 s | 37,7 s |
| volle Aufloesung | 5,16 s | 32,0 s |
| `--image-max-tokens 1024` | 2,24 s | 12,6 s |
| `--image-max-tokens 768` | 1,55 s | 8,5 s |

- CUDA Tile-FA Kopfgroesse 64 / 32 Spalten: 128 statt 256 Threads (Encode 2,78 -> 2,42 s, LFM2.5 unveraendert). Zurueck mit `-DGGML_CUDA_FATTN_TILE_D64_NTHREADS=256`.
- `half_kq`: K*Q-Summen mit hfma2 fuer Kopfgroesse 40/64/72/80, nur wenn die Op keine F32-Praezision verlangt. Die LLM-Graphen verlangen sie immer; mtmd nur ohne `LLAMA_MTMD_FA_PREC=f16`. Aus mit `GGML_CUDA_FA_TILE_HALF_KQ=0`. Encode -10 %.
- RoPE im magevl-Graph ohne Permute/Cont: identische Ausgabe, -4 %.
- `GGML_VK_FA_SCALAR_{BR,BC,WG,ROW_SPLIT,OCC}`: Overrides der Vulkan-Scalar-FA fuer grosse Batches; die Defaults sind auf Vega fast optimal.
- `--image-max-tokens` wirkt jetzt bei magevl. Auf Vega sind FA (600 GFLOPS) und Prefill (135 t/s) rechengebunden; dort hilft nur die Tokenzahl.
- Die GPU-FA-Kernel bilden K*Q in FP16; beim Mage-ViT weicht das deutlich von der CPU ab (Cosinus 0,984 CUDA, 0,991 Vulkan, Q8_0-mmproj 0,982). Klick- und Lesetests aendern sich dadurch nicht.

Artefakte (gitignored): `benchmark-results/mage-vl-cowork-20261102/` (`vlbench.py`, `embdump.cpp`, `README.md`). Start: `start-mage-vl-cowork.sh`.

# CMOE-Prefill bei knappem VRAM vom 2026-11-01

**Ergebnis: Passte der Prefill-Ubatch nach einer Decode-Phase nicht mehr in den VRAM, fiel der Server direkt auf den Decode-Ubatch 64 zurueck und versuchte vor jedem 64er-Batch erneut die volle Reservierung. In agollm rechnete Clover-35B so einen 36,7k-Tokens-Prompt mit 30 t/s (20 Minuten). Neu: `LLAMA_CMOE_PREFILL_STEPDOWN` (Default 1) halbiert den Prefill-Ubatch bis knapp ueber den Decode-Ubatch und behaelt die passende Groesse, bis die Slots leer laufen. Unter gleicher Klemme (500 MiB belegt) 222,5 statt 40,0 t/s.**

- **Ursache:** Der Decode-Wechsel schrumpft den Compute-Puffer (gallocr-Shrink). Waehrenddessen belegen CUDA-Pool, Expertenpuffer und der DFlash-Draft den freien Platz; der naechste Prefill braucht 606 MiB fuer Ubatch 3072 und bekommt sie nicht. Jeder Fehlversuch raeumt zusaetzlich die CUDA-Graphen ab.
- **Test** (Clover-Rezept auf eigenem Port, `hog` haelt per cudaMalloc 500 MiB nach dem ersten Decode, frei bleiben 358 MiB):
  - Neu: 3072 und 1536 scheitern, 768 passt. 9852-Token-Prompt 222,5 t/s, 3276 Tokens 205,9 t/s.
  - Alt (`LLAMA_CMOE_PREFILL_STEPDOWN=0`): 3276 Tokens 40,0 t/s, 48 gescheiterte Reservierungen.
  - Ohne Klemme danach: wieder 3072, 9852 Tokens 405,7 t/s (Grenze wird beim Leerlauf zurueckgesetzt).
- **Absturz behoben:** Bei so wenig VRAM scheiterte danach die Reservierung des DFlash-Draft-Graphen (41 MiB). `ggml_backend_sched_alloc_splits` ignorierte den Rueckgabewert von `ggml_gallocr_reserve_n`, `ggml_gallocr_alloc_graph` legte die Tensoren in einen NULL-Puffer (Segfault). Jetzt meldet beides einen Fehler, der Draft schreibt "llama_decode returned -2" und das Modell decodiert ohne Entwurf weiter.
- Alle Startskripte mit CMOE-Prefill setzen den Knopf, ebenso die 18 agollm-Rezepte. Ein leerer Wert gilt als Default.

Messprogramme: scratch `stepdown/hog.cu`, `run.sh`, `long.json`/`mid.json`.

# SenseNova-Loop-9B-Preview Q3_K_M vom 2026-11-01

**Ergebnis: Die Architektur `sensenova_loop` (Qwen3.5-9B-Hybrid, Schichten 4..27 laufen zweimal, zwei mHC-Residual-Streams mit Sinkhorn-Router um jede Teilschicht) ist in den Fork portiert und laeuft voll auf der 1660 Ti: Decode 23,2 t/s (erste Portierung 20,4), Prefill ~255 t/s, Code-Edits mit ngram-simple 63,8 t/s. CPU und GPU liefern denselben Greedy-Text. Nachgeruestet: der trainierte MTP-Kopf aus dem HF-Repo. ngram-simple plus MTP bringt mit Server-Sampling Code 29,5, Thinking 27,7-28,3, Edits 70,3 und deutsche Prosa 23,9 t/s (nur ngram: 22,2 / 20,8-21,6 / 64,6 / 22,6). Dafuer sinkt der Kontext auf 16384 mit f16-KV (VRAM-Spitze 5470-5516 MiB).**

Messungen, Werkzeuge und Profile: `benchmark-results/sensenova-loop-9b-20261101/` (README). agollm war gestoppt.

- **Portierung (aus GuideboardLabs/llama.cpp-sensenova-loop, dort nur CPU/Vulkan):**
  - Neue Ops `ggml_mhc_route`/`ggml_mhc_merge` (hinter `GGML_OP_GLU` angehaengt, Sinkhorn-Iterationen und Epsilon als Op-Parameter), CPU und neue CUDA-Kernel (`ggml-cuda/mhc.cu`), `test-backend-ops` test_mhc.
  - `llama_model_sensenova_loop` erbt von qwen35 und liest nur `mhc.streams`/`mhc.layer_kinds`. Der qwen35-Lader ueberspringt die Bloecke 28..51 und kopiert die Layer 4..27; der qwen35-Graph hat den Zwei-Stream-Pfad.
  - `--decision-seqs 8` (Default) kostet hier 703 MiB Recurrent-State; Rezept und Skript setzen 0.
- **Q3_K-Matvec ist der Engpass:** 57 % der Kernelzeit, 134 GB/s gegen 283 GB/s bei Q4_K; begrenzt durch Lade- und Integerbefehle, nicht durch DRAM.
  - `ggml_cuda_vsub4_i8`: `((a | 0x80808080) - b) ^ 0x80808080` statt `__vsubss4`, das NVIDIA seit Maxwell emuliert. An allen 14 Stellen (Q3_K/Q6_K-Matvec, MMQ-Loader Q4_0/Q5_0/Q3_K/Q6_K, FA-Dequant Q4_0/Q5_0) sind die Bytes kleiner 0x80 und keine Spur saettigt, das Ergebnis ist gleich. `-DGGML_CUDA_SWAR_VSUB=0` schaltet zurueck.
  - Q3_K-MMVQ mit VDR 2 (`GGML_CUDA_Q3_K_MMVQ_VDR`): zwei benachbarte ints teilen Skalen und q8_1-Bloecke. VDR 1: 22,57, VDR 2: 23,21, VDR 4: 21,30 t/s.
  - `GGML_CUDA_MMVQ_Q3_K_NCOLS1_ROWS=2` im Rezept und Skript (0: 20,7, 1: 20,0, 2: 23,2, 4: 20,9 t/s). Der Default bleibt 0, weil derselbe Knopf geroutetes Q3_K (MUL_MAT_ID) trifft.
- **A/B gegen die alten Kernel** (gleiche CMake-Optionen inkl. `GGML_CUDA_TURING_MMQ_DP4A`, A/B/A/B): SenseNova tg128 21,13 -> 22,79 (+7,9 %), Spark-X2.6 Q6_K 62,5 -> 64,0 (+2,5 %), FrogNano 55,5 -> 56,0 (+0,9 %), Prefill unveraendert. Ein Build mit Standardoptionen hat kein DP4A-MMQ (Prefill 290 statt 800 t/s) und taugt nicht als Vergleich.
- **Nicht uebernommen:** Router-Reduktion auf 8/16 Bloecke verteilt plus Abschlusskernel und Sinkhorn parallel zum Schreiben (beides 23,1-23,4 t/s, Router nur 3,7 % der Zeit). CUDA-Graphen fuer dichte Modelle wieder einschalten (`llama-expert-tier` setzt `GGML_CUDA_DISABLE_GRAPHS=1` fuer jedes Modell): MiMo 40,7 / 40,7, FrogNano 55,0 / 54,9 t/s, kein Gewinn.
- **Kontext:** f16-KV schlaegt q8_0 (tg128 23,2 / 22,0; bei 16k 21,2 / 18,8; q8_0 bei 32k 16,4). ctx 20480 f16: 17,5k-Prompt mit 221 t/s, Decode 20,9 t/s, 5468 MiB; ctx 24576 erreichte 5696 von 5748 MiB. KVFlash aus (LRU nimmt verdraengte Bloecke aus der Attention).
- **Spekulation:** ngram-simple Code-Edit 63,8 t/s (855/1200 angenommen) gegen 22,7 ohne, Prosa -1 bis -3 %; ngram-mod (n-match 16) 47,9 t/s. Die Greedy-Ausgabe weicht erst an einer Beinahe-Gleichheit ab (Batch-Verify-Rundung).
- **MTP-Kopf:** Die guideboardlabs-GGUF laesst ihn weg; `mtp.safetensors` (243M Parameter, BF16) liegt im HF-Repo, die Modellkarte nennt MTP trainiert.
  - `scripts/sensenova_loop_add_mtp.py` haengt ihn als Block 56 an (Norm +1 wie der Rumpf, per Range-Request an Schicht 3 geprueft); `download-sensenova-loop-9b.sh` laedt und baut ihn (Q4_0, +131 MiB; gleiche Trefferquote wie Q8_0).
  - Fork: `sensenova_loop` bekommt fuer den MTP-Kontext den reinen Attention-KV-Cache wie qwen35.
  - `LLAMA_MTP_PROCESS_CHUNK` (Default 8 wie bisher, 0 = Draft-Ubatch): Der MTP-Nachlauf rechnete in 8er-Haeppchen mit Logits je Haeppchen und las so bei einem 13k-Prompt 1668-mal den LM-Kopf. Mit 0: Prefill 199,8 -> 221,8 t/s (nur ngram 225,4), Edit 63,2 -> 70,1 t/s, Trefferquote gleich. Rezept und Skript setzen 0.
  - FrogNano (nur MTP, ohne mmproj wie in agollm), A/B/A/B: 6k-Prompt 569/552 -> 675/662 t/s (+19 %); Decode, Trefferquote und VRAM gleich, weil die Verify-Batches (3 Tokens) unter 8 liegen. `start-frognano-4b.sh` und das agollm-Rezept setzen 0.
  - Ling-3.0-tiny mit NextN (`start-ling-tiny-mtp.sh`), A/B/A/B: 6k-Prompt 1008 -> 1174 t/s, 1k-Prompt ~1085 -> ~1280 t/s; greedy Edit 45,3 / 46,8 t/s bei gleicher Trefferquote. Beide Ling-tiny-Skripte setzen 0.
  - Qwen3.6-35B-A3B im MTP-Modus (`start1660.sh`, sonst DFlash): 0 und 256 lassen den 6k-Prefill gleich (405 / 411 t/s, die CPU-Experten dominieren), Decode +2-4 % an der Rauschgrenze, aber die VRAM-Spitze steigt 5390 -> 5570 MiB. Bleibt 8, ebenso `start.sh`/`start1080.sh` (gleicher Kopf, andere Maschine). Ornith hat keinen NextN-Kopf. Alle MTP-faehigen Startskripte haben den Knopf jetzt ausdruecklich.
- **FrogNano mit mmproj (Bilder) repariert:** `start-frognano-4b.sh` startete mit Projektor nicht mehr bzw. stuerzte ab. Drei Fehler, alle im Fork behoben bzw. im Skript beruecksichtigt:
  - `server_tokens::get_tokens()` verlangte "kein mmproj geladen". Der Spekulationspfad nimmt bei Text-Prompts die Tokens per Referenz, also `GGML_ASSERT(!has_mtmd)` bei jeder Textanfrage mit Projektor und MTP. Jetzt reicht "kein Bild im Prompt".
  - Ein gescheitertes Bild machte `slot.release(); continue;`. Aus der frueheren Slot-Schleife ist im Fork ein Lambda mit `while (true)` geworden, der Code las danach den freigegebenen Task (Segfault). Jetzt `return`. Betraf jedes Modell mit Projektor, in agollm holo4.
  - KVFlash ordnet jeder Position einen Slot zu, M-RoPE-Bildtokens teilen sich eine Position: Bilder gehen nur ohne KVFlash. Die Meldung sagt das jetzt ("tokens that share a position"), das Skript bricht bei Projektor plus KVFlash mit Erklaerung ab.
  - Speicher: Der MTP-Draft-Kontext bekommt kein KVFlash und haelt den ganzen Kontext (f16 bei 262144: 1024 MiB). Projektor auf der GPU passt nicht (OOM schon bei 32768), auf der CPU kodiert er ein 300-Token-Bild in ~3,3 s. Neuer Default im Skript: Projektor auf der CPU, KVFlash aus, ctx 49152 (35k-Prompt 431 t/s, Decode 45 t/s, Spitze 5432 MiB; 65536 passt nicht). Draft-KV q8_0 braucht einen FA-Umwandlungspuffer von 205 MiB (Spitze 5494), bleibt also f16 (`DRAFT_TYPE_K/V`). Nur Text wie agollm: `MMPROJ="" LLAMA_KVFLASH="8192" CONTEXT="262144"`.
  - Nicht behoben: Beim Beenden per SIGTERM segfaultet der Server gelegentlich in `ggml_backend_cuda_synchronize` (dmesg, 3 Faelle).
  - Greedy, ctx 8192: MTP n_max 1 Edit 31,0, Deutsch 24,7 (57 % angenommen), Code 29,5; n_max 2 Deutsch 21,0 (34 %); p_min 0,5/0,75 nicht besser. Abweichungen zum Lauf ohne Spekulation nur an Beinahe-Gleichstaenden (0,445 gegen 0,439; ngram kippt dasselbe Token).
  - VRAM: Kopf 131, zweiter Recurrent-State-Slot fuer den Rollback 88 MiB, dazu KV und Compute. ctx 20480 5712 MiB (zu knapp), 18432 5590, 16384 5470-5516. Prefill-Ubatch 256 statt 512: gleich schnell, 70 MiB weniger.
- **Qualitaetsprobe (Thinking an):** 5/6 (Schlaeger/Ball, Werktage Maerz 2024, drei deutsche Saetze mit "Im", Tool-Call, merge_intervals; roemische Zahlen nach 4928 Tokens falsch).
- **agollm:** Rezept `sensenova-loop-9b` (Aliase `sensenova`, `sensenova-loop`), nur manuell waehlbar (alle Skills 1), mit MTP-GGUF, `ngram-simple,draft-mtp`, ctx 16384. `workers/llama` aus `build-main-sm75` aktualisiert, Backups `runtime/llama-build-before-sensenova-20261101T012802Z` und `...-before-sensenova-mtp-20261101T121302Z`. Test ueber agollm: 38,8 t/s mit Thinking, 200 von 247 Drafts angenommen.

Dateien: `download-sensenova-loop-9b.sh`, `start-sensenova-loop-9b.sh`, `scripts/sensenova_loop_add_mtp.py`.

# Systemebene: PCIe, Treiber, Kernel, Kuehlung vom 2026-10-31

**Ergebnis: Kein wirksamer Software-Hebel. Die PCIe-Paketgroesse (Max Payload 256 statt 128 Byte per `pci=pcie_bus_perf`) aenderte nach einem Neustart weder Bandbreite noch Qwen-Prefill und wurde wieder entfernt. Alles andere ist Hardwaregrenze oder schon optimal; die CPU laeuft unter Qwen-Last thermisch begrenzt.**

- **PCIe:** Die GPU kann x16, der Renoir-Root-Port nur x8 Gen3 (Hardware). Gepinnt H2D 6,64 / D2H 6,68 GB/s, ~85 % der Rohrate (7,88 GB/s); das passt rechnerisch zu 128-Byte-TLPs, war aber nicht die Ursache (siehe unten). Root-Port kann MPS 512, die GPU 256, beide stehen auf 128. `pci=pcie_bus_perf` setzte Root-Port 512 und GPU 256 (MRRS 256 statt 512), keine AER-Fehler. Gemessen (gleichzeitig kamen Kernel 7.2.6 und Treiber 595.104 dazu): H2D/D2H 6,69/6,76 -> 6,70/6,76 GB/s, Qwen-Prefill eines 3k-Prompts (`tools/qwenpp.sh`, 6 Laeufe, tokengleich) 346,4-347,6 -> 347,2-348,3 t/s. Die Bandbreite begrenzt also nicht die TLP-Groesse (der Root-Complex liefert Lese-Completions offenbar weiter in kleinen Stuecken); Parameter wieder entfernt.
- **IOMMU:** translated, lazy. Als Bandbreitengrenze nicht ausgeschlossen, `iommu=pt` nicht getestet (Neustart); erwarteter Gewinn hoechstens klein, da 85 % der Rohrate fuer Gen3 x8 ueblich sind.
- **CPU:** acpi-cpufreq (kein amd_pstate auf diesem Renoir-BIOS), Governor performance, Boost aktiv: 4,28 / 4,12 / 3,92 GHz bei 1 / 8 / 16 Threads. Unter Qwen (CPU-Experten plus GPU) Tctl im Mittel 96 C, 77 von 83 s ueber 95 C, 3,75-3,87 statt 4,1 GHz. GPU auf 1500 MHz begrenzt (`nvidia-smi -lgc`, 18 W weniger): CPU-Temperatur und -Takt unveraendert, Qwen 49,7 statt 50,8 t/s; verworfen. `fan_mode` 0 vs 4 (ideapad): identisch. Kein Software-Weg zu mehr Kuehlung.
- **GPU:** 80-W-Limit fest (mobil), unter Qwen-Prefill zeitweise SW Power Cap. Runtime-PM aus, ASPM auf dem GPU-Link aus. Persistenzmodus: CUDA-Start 373 ms mit und ohne.
- **RAM/NVMe:** 2x16 GB DDR4-3200 Dual-Rank, Dual-Channel (optimal). NVMe K3 laeuft Gen3 x4 (Slot), der Controller begrenzt Random-Reads vorher (0,9-1,0 GB/s); APST greift erst nach 100 ms Leerlauf, Interrupt-Coalescing aus, kyber = none (Strata-Runde).
- **Speicherverwaltung:** swappiness 180 mit 16 GiB zram verdraengt eher fremde Heaps als den Modell-Page-Cache: guenstig fuer Ling/Kolibri. THP madvise; `READ_ONLY_THP_FOR_FS` ist nicht gesetzt, Modell-mmaps bleiben 4-KiB-Seiten.
- **Mitigations:** Retpoline, STIBP always-on, Safe RET aktiv. `mitigations=off` waere moeglich, schwaecht aber die microVM- und Browser-Isolation; nicht empfohlen.

Messprogramme: scratch `sysbench/bw.cu` (PCIe), `init.cu` (CUDA-Start), `sample.sh` (Telemetrie); Laeufe in `benchmark-results/avalon-review-20261031/runs/qtherm`, `ktherm-1`, `qclk-*`.

# Avalon-Review: Prompt-Cache, asynchrone Split-Kopien und Graph-Cache vom 2026-10-31

**Ergebnis: Aus der Analyse von freriadoc/Avalon (llama.cpp-Fork fuer Qwen3.8-Flash-Next auf RX 7900 XT) wurden drei Punkte gemessen. Avalons Regel, den RAM-Prompt-Cache bei Modellen groesser als der RAM abzuschalten, gilt hier nicht: Ling behaelt ihn. Asynchrone Eingangskopien der CPU-Splits bringen Kolibri +2,5 % und Ling +1 %, tokengleich; beide Rezepte und Startskripte setzen sie jetzt. Ein Graph-Cache pro Form fuer spekulatives Decoding laeuft tokengleich, bringt Qwen aber nur +0,5 % (Rauschen).**

Messungen und Skripte: `benchmark-results/avalon-review-20261031/`. agollm war gestoppt.

- **Prompt-Cache (Avalon 57c58e00):** `tools/cachebench.py` fuehrt vier verschiedene Chats (1,7k-2,4k Tokens, `cache_prompt: true`), einen Decode-Test und eine Folgefrage zu Chat 1 auf einem Server aus. Mit `--cache-ram 8192` belegen vier gespeicherte Chats ~2 GiB, die dem Page-Cache fehlen: Decode 7,33 statt 7,63 t/s (-4 %), 32 statt 29-31 GB SSD-Reads. Die Folgefrage stellt dafuer 1803 Tokens aus dem Cache wieder her und rechnet 29 neu (3,5-3,8 s statt 42-50 s Prefill). Avalon prefillt mit ~1600 t/s, dort kostet ein Neuaufbau wenig. Das Ling-Rezept setzt `LLAMA_ARG_CACHE_RAM` jetzt ausdruecklich auf 8192.
- **Asynchrone Split-Kopien (Avalon 98a8dc2b, dort +5,3 %):** entspricht unserem `GGML_SCHED_ASYNC_D2H_COPY=1` plus `GGML_SCHED_DEDUP_DST_SYNC=1`, das bei Kolibri und Ling fehlte. Kolibri, vier verschachtelte Runden nach einem Aufwaermlauf: 17,45 -> 17,89 t/s, vorn in 3 von 4 Paaren, kleinste Streuung. Ling: 7,50 -> 7,58 t/s (im Rauschen; die SSD begrenzt). Cold-First plus Defer bei Kolibri: Mittel 18,50, Median 18,0 t/s, aber von einem schnellen Lauf getragen (Slab-Faults schwanken je Lauf zwischen 3,8 und 9 %); nicht uebernommen.
- **Graph-Cache pro Form (Avalon a9a8168e):** Spekulatives Decoding wechselt die Graphformen (Verify 5 Tokens, Decode 1 Token); `llama_context` behielt nur den letzten Graphen. Umgesetzt: Scheduler-Plaene (`ggml_backend_sched_plan_*`), ein Graph je kleiner Form (`LLAMA_GRAPH_SMALL_TOKENS` 16, `LLAMA_GRAPH_SMALL_SHAPES` 8, 0 schaltet ab) und gesicherte Eingabe-Bindungen der Backend-Sampler (ohne sie las ein wiederverwendeter Graph veraltete Indizes: illegal memory access in `set_rows`). Nebenbei gefunden: Der Allokator legte die Compute-Puffer bei jedem Formwechsel neu an (CUDA0 12,63 <-> 13,30 MiB, Host 0,50 <-> 0,82 MiB, ~25-mal in 128 Tokens); er verkleinert jetzt nur noch auf hoechstens die Haelfte und um mindestens 64 MiB (`GGML_ALLOC_SHRINK_RATIO` 0.5, `GGML_ALLOC_SHRINK_MIN_MIB` 64; 1 und 0 stellen das alte Verhalten her). Qwen3.6 DFlash, drei verschachtelte Runden, alle 54 Antworten identisch: alte Binary 50,02, nur Allokator 50,27, Allokator plus Plaene 50,31 t/s. Die Neubauten sinken von 72/38 auf 22/19 je Request, der Gewinn bleibt im Rauschen: Die restlichen Neubauten entstehen, wenn der KV-Bereich ueber eine 256er-Stufe waechst. Beides bleibt standardmaessig an; `start1660.sh`, `router1660.sh`, `start-kolibri-1.sh`, `start-ling-3-flash.sh` und die agollm-Rezepte qwen3.6-35b-a3b-hybrid, kolibri-1 und ling-3-flash setzen die vier Parameter ausdruecklich.

# Ling-3.0-flash Q4_K_M von der SSD vom 2026-10-30

**Ergebnis: inclusionAI/Ling-3.0-flash (127B MoE, 512 Experten top-8 plus ein Shared Expert, KDA/MLA-Hybrid, eine MTP-Schicht) laeuft als bartowski-Q4_K_M (72,5 GiB, 2,4x RAM) auf der 1660 Ti mit ~7,5 t/s Decode. Ein Prompt mit 3,9k Tokens prefillt mit 33-41 t/s, kurze Prompts mit 7-11 t/s. Die Experten streamen von der SSD; beim Decode liest sie 0,9-1,2 GB/s, ihr Maximum. Eingebaut als `start-ling-3-flash.sh` und agollm-Rezept `ling-3-flash` (nur von Hand waehlbar).**

Der Fork kann `bailingmoe3` seit b0ce1363b (auch in `build-main-sm75` und agollm `workers/llama`). Auf der GPU liegen Attention, KDA, Router, Shared Experts, die zwei dichten Schichten und ein statisches Hot-Set; der Rest der 20 480 Experten-Slices (je 3,4 MB) kommt aus dem Page-Cache oder der SSD. Wichtig: Fuer `bailingmoe3` startet das Tiering nur mit `LLAMA_EXPERT_HOT` oder `LLAMA_EXPERT_S`; ohne beides rechnet die CPU alle Experten und `LLAMA_EXPERT_USAGE` schreibt nichts. Das Profil `profiles/ling-3-flash-chat.csv` stammt aus 14 agollm-artigen Prompts (3,3k Tokens, S=8 mit ADAPT=1 aufgezeichnet): Top-16 je Schicht decken 26 %, Top-64 51 %, Top-128 70 % der Expertenwahlen. Das Auto-Fit setzt S=12 (2,13 GB frei, 136 MB je Slot), 23 % Abdeckung.

Messung: agollm gestoppt, A/B/A/B ohne Cache-Raeumung, je ein 3,9k-Token-Prompt (sein Prefill zieht alle Experten durch den Cache), dann drei Kurzprompts mit 256 Greedy-Tokens.

| Variante | Decode t/s (Mittel je Runde) | Ergebnis |
| --- | ---: | --- |
| Basis: Hot-Set S=12, RAM-Lock 12 GiB | 7,23 / 7,11 / 7,25 / 7,32 | |
| Cold-First + Defer-Host-Inputs | 7,21 / 7,27 | tokengleich, kein Gewinn |
| RAM-Lock 0 GiB | 7,39 / 7,46 | **uebernommen** (Lock senkt Fehlseiten 35 -> 30 %, spart aber keine Zeit) |
| RAM-Lock 18 GiB | 7,21 / 7,16 | |
| ADAPT=1 (adaptives Hot-Set) | 7,45 / 7,37 | gegen Basis 7,61 / 7,43 |
| MTP-Draft n=1 | 7,59 / 7,80 | jeder Draft angenommen (127/127 je Prompt) und Greedy-Ausgabe weicht ab: Verify-Pfad verdaechtig, nicht uebernommen |
| MTP-Draft n=2 | 6,98 / 6,71 | langsamer |
| Prefill-ubatch 4096 | 7,71 / 7,54 | Prefill 15 statt 37 t/s, S faellt auf 8 |

Ohne Hot-Set aus kaltem Cache (erster Lauf): 6,7 t/s ueber die 14 Profil-Prompts. Ueber agollm: 41-Token-Frage nach 58 s beantwortet (10 s Laden, 4,8 s Prefill, 298 Tokens mit 7,2 t/s), Denken (englisch) und deutsche Antwort sauber getrennt. Nicht gemessen: Decode bei langem Kontext (MLA-KV ist mit 7 Schichten zu 576 Werten je Token klein) und Threads ueber 8 (bei Kolibri ohne Gewinn).

Artefakte (gitignored): `benchmark-results/ling-3-flash-20261030/` (`tools/mbench.py`, `tools/abn.sh`, `runs/`, `ab*.txt`, `profile-corpus.jsonl`). Modell: `~/models/ling-3-flash/` (sha256 geprueft, `download-ling-3-flash.sh`).

# Phonon-2.5 und Parakeet (ASR) gegen granite-speech vom 2026-10-26

**Ergebnis: FermionResearch/Phonon-2.5 (Parakeet-TDT-0.6B-v3 in Low-Bit-Form, 156 MB, CPU) und das volle Parakeet-TDT-0.6B-v3 ueber audio.cpp auf der Vega transkribieren 6-15x schneller als die aktive agollm-ASR granite-speech-5.0-2b, machen aber mehr Wortfehler. Beide sind in agollm als Auswahl eingebaut; granite bleibt aktiv.**

Testsatz: 25 FLEURS-de-Testaufnahmen (echte Sprache, Mittel 14 s) und 24 Assistenten-Saetze (phonon-TTS Annika/Anton, 2-5 s). WER ohne Zahl-Token, weil Phonon und Parakeet Ziffern schreiben, granite Zahlwoerter.

| Engine | WER FLEURS | WER Assistent | Latenz Median FLEURS / Assistent |
| --- | ---: | ---: | ---: |
| granite-speech 5.0 2B Q8_0 (agollm, Vega) | 3.82 % | 1.63 % | 3.02 / 1.33 s |
| Parakeet-TDT-0.6B-v3 Q8_0 (audio.cpp 820db90f, Vega) | 4.96 % | 2.72 % | 0.56 / 0.24 s |
| Parakeet-TDT-0.6B-v3 F16 (audio.cpp, Vega) | 4.96 % | 2.72 % | 0.56 / 0.23 s |
| Phonon-2.5 (fermion-research 0.2.15, CPU 8 Threads) | 6.11 % | 3.80 % | 0.32 / 0.11 s |
| Parakeet ueber agollm | 4.96 % | 2.72 % | 0.49 / 0.20 s |
| Phonon-2.5 ueber agollm | 6.11 % | 3.80 % | 0.36 / 0.16 s |

Roh-WER (Zahlen mitgezaehlt) FLEURS: granite 5.24, Parakeet Q8_0 5.06, F16 4.89, Phonon 5.93 %. Q8_0 und F16 sind gleich genau; agollm nutzt Q8_0. Fehler von Parakeet und Phonon: getrennte Komposita ("ueber morgen"), Flexion ("Stelle", "mache"), Eigennamen; Phonon zusaetzlich einzelne Fehlwoerter ("Huerdenschadens" statt "Hirnschadens"). Beide ignorieren `language` und erkennen die Sprache selbst.

Einbau in agollm (`internal/asr`): `config.ASR.Kind` = `fermion` (`fermion serve <Cache-Verzeichnis> --served-model-name phonon-2.5`, `HF_HUB_OFFLINE=1`, Start 2 s) oder `audiocpp` (`audiocpp_server --config runtime/asr-audiocpp.json`, Vulkan0, Start 3-4 s). Dabei aufgefallen: Push-to-Talk in der UI schickt WebM/Opus, das llama-server (und audio.cpp) nicht dekodiert -- auch granite lieferte "Failed to load image or audio file". agollm wandelt jetzt jeden Nicht-WAV-Upload per ffmpeg in 16-kHz-Mono-WAV.

Artefakte (gitignored): `benchmark-results/asr-phonon25-20261026/` (`tools/asr_eval.py`, `tools/wer_summary.py`, `asr-eval*.json`, FLEURS-Ausschnitt, synthetische Saetze). Modelle: `~/models/parakeet-tdt-0.6b-v3/` (Q8_0 und F16, sha256 geprueft), Phonon im fermion-Cache.

# Ming-3.0-TTS 0.5B und audio.cpp auf der Vega vom 2026-10-26

**Ergebnis: Ming 3.0 TTS (audio-cpp Q8_0) laeuft mit audio.cpp (Commit 820db90f, Vulkan-Build) auf der Vega, aber langsamer als Echtzeit: RTF 1.33 (CPU mit 8 Threads 1.0). Die aktive agollm-Engine phonon 40M liegt auf der CPU bei RTF 0.09. Verstaendlich sind beide (WER 0 % auf drei deutschen Texten). audio.cpp lohnt sich fuer dieses Modell auf dieser Hardware nicht; agollm bleibt bei phonon.**

| Warm, deutsche Texte 3-18 s Audio | RTF | Hinweis |
| --- | ---: | --- |
| phonon 40M (agollm, CPU, aktiv) | 0.086-0.095 | volle WAV nach 0.3-1.5 s |
| Ming Q8_0, audio.cpp, Vega Vulkan | 1.32-1.38 | 107 ms Rechenzeit je 80-ms-Patch |
| Ming Q8_0, audio.cpp, CPU 8 Threads | ~1.0 | |
| Modellkarte: audio.cpp auf RTX 5090 | 0.17 | Python BF16 dort 0.65 |

Warum audio.cpp auf CUDA 3.8x schneller als Python ist: Je 80-ms-Patch laufen ein Backbone-Schritt (n=1), zehn Flow-Schritte mit CFG (3 Token x 2 Zweige = 6 Spalten) und ein Aggregator. In PyTorch eager sind das Hunderte kleiner Kernel mit Python-Dispatch je Patch, auf einer RTX 5090 also CPU-gebunden. audio.cpp baut die Graphen einmal und verwendet sie wieder, packt QKV und Gate/Up, schreibt einen statischen KV-Cache per set_rows, nutzt Flash-Attention, rechnet beide CFG-Zweige in einem Batch und laedt Q8-Gewichte.

Auf der Vega zaehlt das kaum, die GPU ist busy: 4.31 s GPU-Zeit bei 4.35 s Wandzeit (Vulkan-Perf-Logger). Matrix-Vektor mit 6 Spalten (Flow-Kopf, 10 x 107 MB je Patch) erreicht nur 18-26 GB/s gegen 41-44 GB/s bei einer Spalte (Backbone); Flow 46 %, ROUND_BF16 fuer die BF16-Paritaet 9 %, kleine elementweise Ops 18 %.

Eigene Hebel auf audio.cpps Vulkan-Pfad (Patch `benchmark-results/ming-tts-20261026/audiocpp-vega-experiments.patch`, Checkout wieder auf Upstream):
- ROUND_BF16 weglassen: -9 % je Audiosekunde, WER weiter 0 %.
- Subgroup-Reduktion auf GCN: -5 % je Patch.
- Schlechter: Matmul statt Matrix-Vektor ab 2-4 Spalten (RTF 2.4-2.5), 1, 4 oder 8 statt 2 Zeilen je Workgroup (+17 bis +50 %).

Zusammen waere RTF ~1.15 erreichbar, also weiter nicht echtzeitfaehig. Die Techniken, mit denen audio.cpp gegenueber Python gewinnt, hatte unsere vkrt-Runtime fuer Humaneness schon (gebatchtes CFG, geteilter KV mit Views, FA ohne Umpacken; ~1.05x Echtzeit auf der Vega); die verbleibende Grenze ist die Speicherbandbreite bei zehn Flow-Durchlaeufen je 80 ms. Schneller ginge es nur mit Modellaenderungen (weniger Flow-Schritte, Q4-Flow-Kopf), mit Qualitaetsrisiko, nicht getestet.

Artefakte (gitignored): `benchmark-results/ming-tts-20261026/` (`tools/`, `out/` mit allen WAVs, `exp.txt`, `exp2.txt`, Perf-Log). Modell: `~/models/ming-3.0-tts/`, audio.cpp: `~/src/audio.cpp` (Build `build/linux-vulkan-release`).

# Sage-A1.5 als Planer vom 2026-10-26

**Ergebnis: Sage-A1.5 (InternScience, Feintune von Qwen3.6-35B-A3B; mradermacher i1-Q4_K_M) laeuft mit dem Hybrid-Setup von Qwen3.6 und ist als agollm-Rezept `sage-a1.5` installiert. Am schnellsten ist es ohne Draft (37.3 Token/s; Qwen3.6 mit seinem DFlash-Draft 44.9). Als Planer schreibt es auf fuenf Code-Aufgaben in allen Faellen PLAN.md (Qwen3.6: 4/5) und braucht 62 statt 77 s je Plan; inhaltlich ist es gleichwertig, bei zwei Aufgaben etwas weniger konkret. Die Router-Zuordnung ist unveraendert.**

| Sage-A1.5, greedy, 3 Prompts x 384 Token, A/B/A/B | Token/s |
| --- | ---: |
| Qwen3.6-Rezept (UD-Q4_K_M, DFlash-Draft) zum Vergleich | 44.9 |
| ohne Draft | 37.3 |
| DFlash-Draft von Qwen3.6 (59-84 % angenommen) | 36.6 |
| eigener MTP-Kopf, n_max 3 (85-88 % angenommen, Warm-Slots aus) | 33.1 |
| eigener MTP-Kopf, n_max 3, S=26 | 34.4 |
| ohne Draft, eigenes Heatprofil statt Qwen3.6-Profil | +0.9 % (Rauschen) |

| Plan-Schritt ueber agollm (Planer festgepinnt, Abbruch beim Start der Umsetzung) | Sage-A1.5 | Qwen3.6 |
| --- | ---: | ---: |
| PLAN.md geschrieben | 5/5 | 4/5 (Snake: kein workspace_write) |
| Zeit je Plan (inkl. Laden) | 57-71 s, Mittel 62 | 60-93 s, Mittel 77 |
| Bibliotheken (Three.js, Tailwind) ueber workspace_libraries | beide | beide |

Inhalt: Snake gut (Umkehrschutz, Pfeiltasten-Scrollen). Sonnensystem bei beiden gut, beide empfehlen fuer OrbitControls ein CDN, obwohl der Umsetzer nichts aus dem Netz laden darf. Duplikatfinder: Sage ohne Namenskonflikte im Papierkorb, Qwen mit. Kanban: Sage ohne `darkMode: 'class'` fuer Tailwind, Qwen konkreter (Datenmodell, Events). Rate-Limiter gleichwertig.

- Rezept `sage-a1.5`: Hybrid-Werte von Qwen3.6 (S=20, W=8, q4_0-KV, 64k), kein Draft, Heatprofil aus 12 eigenen Prompts (`workers/llama/assets/sage-a1.5-chat.csv`), Sampling laut Karte (temp 1.0, top_p 0.95, top_k 20, presence_penalty 1.5), Chat-Template aus dem GGUF (Tool-Calls, `verification`). Skills vorlaeufig unter Qwen3.6, damit `installed_test.go` dieselbe Zuordnung haelt.
- Die Qwen3.6-DFlash-Vorlage passt nicht gut zu Sage; der MTP-Kopf trifft oft, entwirft aber Token fuer Token und schaltet die Warm-Slots ab.

Artefakte (gitignored): `benchmark-results/sage-a15-20261026/` (`tools/`, `runs/`, `plans/` mit allen PLAN.md, `profile/`, `t1-spec.txt`, `t2-profile.txt`, `t3-planner.txt`).

# Strata-Ideen vom 2026-10-26

**Ergebnis: Kolibri-1 decodiert im agollm-Rezept mit +13 % (16.3 -> 18.4 Token/s, A/B/A/B mit 3.5k-Token-Prompt) und streut kaum noch. Zwei Strata-Ideen tragen: weniger Kontext-VRAM fuer mehr heisse Experten (16k statt 64k) und ein mlock-Budget fuer die heissesten CPU-Experten. Tail-Skip ist schnell, aber zu verlustbehaftet, und bleibt opt-in. Rezept und `workers/llama` (libggml-cpu, libllama) sind in agollm installiert. Kein Commit.**

Grundlage: Strata 0.2.6 (github.com/niko1221/strata), Doku und `src/core/expert_source.cpp`. GTX 1660 Ti, Ryzen 7 4800H, Performance-Profil, agollm gestoppt, greedy, 3 Thinking-Prompts x 384 Token, Werte in Token/s.

| Hebel | Modell | Basis | Variante | Ergebnis |
| --- | --- | ---: | ---: | --- |
| Kontext 16k statt 64k (S 19 -> 27) | Kolibri | 14.81 | 18.53 | +25 %, 2/2 Paare; 32k (S=24) +14 % |
| mlock 12 GiB heisse CPU-Experten, nach 3.5k-Prefill | Kolibri 16k | 16.39 | 18.03 | +10 %, 2/2 Paare; fehlende Slabs 16 -> 11 % |
| Altes Rezept gegen 16k + mlock 12 GiB | Kolibri | 16.34 | 18.42 | +13 %, 2/2 Paare; Prefill gleich oder schneller |
| Tail-Skip Rang 6 / Raenge 5-6 | Kolibri 16k | 17.27 | 19.46 / 23.53 | +13 / +36 %, aber KL 0.24 / 0.32, Top-1 81 / 78 % |
| Tail-Skip Rang 8 / Raenge 7-8 (mit DFlash) | Qwen3.6 | 48.36 | 51.26 / 54.34 | +6 / +12 %, KL 0.027 / 0.065, Top-1 91 / 89 % |
| Next-Layer-Prefetch (8) ab kaltem Page-Cache | Kolibri 16k | 13.21 | 13.72 | +4 %, nur 1/2 Paare; bleibt aus |
| CPU-Pinning, ein Thread je Kern (`-C 0x5555 --cpu-strict 1`) | Kolibri / Qwen3.6 | 19.08 / 48.16 | 18.08 / 47.31 | -5 / -2 %; verworfen |

## Was eingebaut ist

- `LLAMA_EXPERT_RAM_LOCK_GIB` (llama-expert-tier.cpp): sperrt nach dem Laden die CPU-Experten mit den hoechsten Seed-Scores per `mlock` im Page-Cache, in einem Hintergrund-Thread (12 GiB in 9-26 s). Nur fuer statische Tiers (ohne Adaption und Warm-Slots). Braucht ein memlock-Limit ueber dem Budget; `agollm.service` hat `LimitMEMLOCK=infinity`, `start-kolibri-1.sh` hebt das Limit soweit erlaubt an.
- `LLAMA_EXPERT_TAIL_SKIP=R` (ggml-cpu.c, fusionierter kalter MoE-Op): ein kalter Experte, den alle Token des Batches nur auf Top-k-Rang >= R (0-basiert) waehlen, wird weder gelesen noch gerechnet; Beitrag null, keine Renormierung (wie Stratas `STRATA_ROUTE_TAIL_SKIP`). Opt-in, nirgends gesetzt.
- `LLAMA_EXPERT_FAULT_STATS=1`: geprueft/fehlende Expert-Slabs und Wartezeit im Fault-Pfad beim Beenden.
- agollm `kolibri-1.yaml`: Kontext 16384, `LLAMA_EXPERT_RAM_LOCK_GIB=12`, `tokens_per_second` 18. Router-Prompts sind auf 4000 Zeichen begrenzt, die Kompaktierung passt direkte Chats an den Kontext an, und der Szenario-Router laesst Kolibri bei zu langen Stufen aus.

## Was nicht traegt

- **Tail-Skip:** Strata misst KL 0.003-0.006 bei top-10 aus 512 (Raenge 8-10). Kolibri (top-6) und Qwen3.6 (top-8) verlieren mit den letzten Raengen deutlich mehr; Qwen Rang 8 entspricht etwa einer Quant-Stufe. Rauschboden: Kolibri 0, Qwen 0.0005 (ubatch 1, Warm-Slots aus).
- **SSD-Lese-Pool mit hoher Queue-Tiefe** (Strata: 32 Threads, 128 tief): nicht gebaut. Die SSD (K3, PCIe 3.0 x4) schafft zufaellig gelesen nur 0.9-1.0 GB/s, schon ab QD 4 (fio, direct, 128k-1M); kyber gegen none ohne Unterschied. Im Betrieb liegen wir bei 0.44-0.54 GB/s in aktiven Sekunden; die Fault-Wartezeit ist ~10 % der Laufzeit, der Gewinn waere hoechstens ~5 %.
- **Gate fuer den Next-Layer-Prefetch:** der Prefetch bringt auch ab kaltem Cache nur ~4 %; ein Gate lohnt den Umbau (Graph-Invalidierung) nicht.
- **iommu=pt:** 12 IOMMU-Gruppen laufen mit DMA-FQ. Nicht getestet (Kernel-Parameter und Neustart); mit `--no-op-offload` geht bei Kolibri wenig ueber PCIe.
- **Draft nur wenn es sich lohnt** (DSpark mit Option "kein Draft"): nicht gebaut; bringt nur bei repetitivem Text etwas, Kolibri liefert in agollm Prosa.

Messmethode: `tools/kl.py` laesst `LLAMA_CMOE_*` und Backend-Sampling weg, sonst ersetzen die Phase-Batches `-ub 1` und alles laeuft ueber den Prefill-Pfad. Kolibri-KL mit S=27 (Wert bei 16k), 4 x 512 Token Prosa aus optimize.md und den agollm-Dokumenten.

Artefakte (gitignored): `benchmark-results/strata-levers-20261026/` (`tools/`, `runs/`, `kl/`, `t1-ctx.txt` bis `t6-final.txt`, `kl-*.txt`, `deployment.json`, Backups).

# Kolibri-1-DSpark vom 2026-10-26

**Ergebnis: Der DSpark-Draft `intuit/Kolibri-1-dspark` ist installiert und funktioniert, macht Kolibri-1 auf dieser Maschine aber nicht schneller (greedy +-0, mit dem Sampling von agollm -9.5 %). Er bleibt opt-in (`KOLIBRI_DSPARK=1` in `start-kolibri-1.sh`); das agollm-Rezept ist unveraendert.**

| agollm-Rezept (64k, S=19), A/B/A/B, 3 Thinking-Prompts x 384 Token | greedy | Sampling (temp 1.0, top_k 128, top_p 0.97) |
| --- | ---: | ---: |
| ohne Draft | 15.40 | 16.71 |
| DSpark n_max 4, p_min 0.25 | 15.37 (+-0) | 15.12 (-9.5 %) |
| DSpark n_max 3, p_min 0.25 | 15.28 (-1 %) | - |
| DSpark n_max 2, p_min 0 (eigener Lauf, Baseline 15.94) | 13.72 (-14 %) | - |
| DSpark n_max 7, p_min 0.85 (eigener Lauf, Baseline 15.94) | 13.05 (-18 %) | - |

## Ursachen

- Der Verify ist teuer: ein Schritt mit k Token rechnet bis zu 6k verschiedene kalte Experten je Layer (384 Experten, top-6, aus RAM und SSD). Gemessen: 1 Token ~52 ms, 3 Token ~130 ms, 4 Token ~160 ms, 8 Token ~280 ms. Mit 3 Token braucht der Break-even ~2.5 akzeptierte Token je Schritt; dazu kommen ~9 ms Draft und Inject je Schritt, auch wenn p_min nichts durchlaesst.
- Die Akzeptanz passt zur Modellkarte (MT-Bench 2.98 Token je Schritt mit FP8 und 7 Draft-Token): Essay 2.6-3.0, Code 2.1-2.3, der deutsche Go-Prompt 1.5-2.2 (Draft auf englischen Daten trainiert). Nur sehr repetitiver Text gewinnt: Zaehlen 1..300 77 % Akzeptanz, 32-38 statt ~19 Token/s.
- Der Confidence-Head sagt 1 - TV voraus (Akzeptanz unter Rejection Sampling) und ist fuer greedy konservativ: ab p_min 0.5 kommen kaum Drafts durch (die dann zu 97-100 % passen), 0.25 war der beste Wert.

## Installation

- `download-kolibri-1-dspark.sh`: laedt Revision a59d588 (SHA-256-Pruefung), uebersetzt die speculators-Config ins DFlash-Format und schreibt `~/models/kolibri-1/Kolibri-1-DSpark-Q8_0.gguf` (443 MB). `aux_hidden_state_layer_ids` [4, 14, 24, 34, 44] zaehlen wie HF-`hidden_states` (k = Eingang von Layer k), deshalb `target_layer_ids` minus 1. `sliding_window` mit `sliding_window_non_causal: false` macht die Block-Attention kausal (`causal_head`). Der Tokenizer kommt aus dem Kolibri-GGUF. Braucht ein Python mit torch, safetensors und numpy (`KOLIBRI_PYTHON`).
- `src/models/kolibri1.cpp`: der Graph setzt `res->t_layer_inp[il]`, damit DFlash/DSpark die Layer-Eingaenge bekommt (ohne Draft keine Wirkung).
- `start-kolibri-1.sh`, `KOLIBRI_DSPARK=1`: n_max 4, p_min 0.25, kombinierter Inject, Experten-Reserve 1200 statt 500 MiB. Der Auto-Fit laeuft vor dem Laden des Drafts und kennt ihn nicht; mit 500 MiB lief der Draft bei 8k Kontext in einen OOM. Mit 1200: 8k Kontext, S=22, Peak 4.9 GB.
- Gegengeprueft: Layer-Offset +1 (Ausgang von Layer 4..44) gibt 13.0 statt 14.4 % Akzeptanz; kausal statt bidirektional 15.5 statt 14.4 %; Sliding Window gegen volle Attention identisch auf kurzen Prompts; kombinierter gegen separaten Inject identisch; Q8_0 trifft wie BF16 (Zaehlen 77 gegen 80 %); BF16 laeuft in einen OOM (Draft-Speicher nicht gemessen).
- Greedy mit Draft weicht in den Token von greedy ohne Draft ab (Multi-Spalten-Kernel im Verify runden anders als der 1-Spalten-Decode); alle Ausgaben sind kohaerent.

Artefakte (gitignored): `benchmark-results/kolibri-dspark-20261025/` (`tools/`, `runs/`, `sweep1.txt`, `sweep2.txt`, `abab.txt`, `abab2.txt`).

# MiniCPM-V-4.7-Optimierung vom 2026-10-25

**Ergebnis: MiniCPM-V 4.7 35B-A3B decodiert mit +29 % (31.8 -> 41.0 Token/s, temp 1.0, ABBA); das Ziel von +10 % ist erreicht.** Die Scheduler-, Tiering- und MMVQ-Aenderungen sind im Hauptbuild und in `workers/llama` installiert. Sechs weitere getierte agollm-Modelle nutzen die neue Ueberlappung (+4 bis +20 %). Kontextgroesse (262144), q4_0-KV und Modellquantisierung bleiben erhalten. Kein Commit oder Push.

| Vergleich (GTX 1660 Ti, Ryzen 7 4800H, Performance) | Referenz | Neu | Gewinn |
| --- | ---: | ---: | ---: |
| MiniCPM-V 4.7, agollm-Rezept, temp 1.0, A/B/B/A (je 3 Prompts x 2, 384 Token) | 31.77 | 40.99 | +29.0 % |
| MiniCPM-V 4.7, greedy, Go/Code 256 Token, Referenz ohne Spec | 31.93 | 44.5 | +39 % |
| MiniCPM-V 4.7, Prompt mit 9098 Token | - | pp 371, tg 40.1 | kein OOM, Peak 5.38 GiB |
| MiniCPM-V 4.7 live ueber agollm (2184-Token-Systemprompt) | - | tg 40.3, pp 297 | |

Referenz ist das bisherige Rezept: Experten komplett auf der CPU (`-no-cmoe -ncmoe 99`) plus DSpark-Draft. Die Benchmark-Prompts (Go-Architektur, Python-Code, Essay) sind nicht im Heatprofil enthalten. Die Ausgaben aendern sich gegenueber der Referenz nur durch Rundung (heisse Experten rechnen auf der GPU), Stichproben auf Deutsch und Englisch sind inhaltlich korrekt.

## Ursachen

- Pro Decode-Token liegen ~15.7 ms in den CPU-Experten (8 x 1.7 MB je Layer, ~35 GB/s von maximal ~40 GB/s) und ~12 ms auf der GPU. Die CPU-Kernel sind nahe an der Speicherbandbreite; der Hebel ist, Experten von der CPU wegzunehmen und GPU- und CPU-Arbeit zu ueberlappen.
- Expert-Tiering war fuer MiniCPM nie mit Heatprofil gemessen: ohne `LLAMA_EXPERT_HOT` und mit ADAPT=0 legt der Tier keine Stores an (irrefuehrende Meldung "VRAM full"). Die Nutzung ist stark schief: 16 Experten je Layer decken auf fremden Prompts 16-46 % der Aufrufe ab, 40 Experten ~45-60 %.
- Mit Tiering liefen die heissen GPU-Experten seriell vor den CPU-Experten (gleicher Stream vor dem D2H) und kosteten ~2.5 ms je Token; bei 16 % Abdeckung brachte Tiering deshalb nichts. `LLAMA_EXPERT_CPU_ASYNC` lief fuer qwen35moe nie asynchron, weil im CPU-Split eine leere RESHAPE-View neben `MOE_COLD` steht; echtes Async (Koordinator-Thread) ist ausserdem langsamer.
- DSpark kostet je Schritt ~8 ms Draft (LM-Head mit 5 Spalten, 6 Markov-Matvecs mit K=256, Radix-Sorts fuer top-k(10)) und der Verify mit 2-4 Token ist auf Turing teuer: MMVQ mit 2-8 Spalten braucht 1.6-2.5x der Zeit von einer Spalte (Block-Reduktion und 16-Bit-Loads dominieren, DRAM nur ~52 %). Sein Draft-Kontext belegt ~1.6 GiB VRAM.

## Aenderungen im Code

- `ggml-backend.cpp`, `GGML_SCHED_DEFER_HOST_INPUTS=1` (opt-in): CPU-erzeugte Aktivierungen werden erst vor ihrem ersten Verbraucher in einen GPU-Split kopiert. Laeuft ein CPU-Split synchron und sind alle Eingaenge des folgenden GPU-Splits verzoegerbar, startet der Scheduler dessen unabhaengigen Kopf vor dem CPU-Split. So laufen heisse Experten und Shared Expert parallel zu den kalten CPU-Experten.
- `llama-graph.cpp`/`llama-expert-tier.*`, `LLAMA_EXPERT_COLD_FIRST=1` (opt-in): der kalte CPU-Knoten wird direkt nach dem Router gebaut (bisher nur mit CPU_ASYNC). `llm_graph_context::moe_overlap` laesst `build_moe_ffn` unabhaengige Arbeit direkt danach einreihen; qwen35moe baut dafuer den Shared Expert vorher (Graph ohne Cold-first unveraendert).
- `ggml-cpu.cpp`: der Async-Check fuer reine `MOE_COLD`-Splits ignoriert leere View-Ops.
- `mmvq.cu`, nur Turing (sm_75), standardmaessig aktiv: fuer 2..8 Spalten ein Warp je Block mit 8 Zeilen (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, IQ4_XS) bzw. 4 Zeilen (Q2_K..Q6_K); fuer kleine K bei einer Spalte ein Warp mit 8 Zeilen statt einem aktiven von vier Warps. `GGML_CUDA_MMVQ_Q8_NCOLS5_ROWS` hat jetzt Default 0 (Tabelle). Beispiele: Q8_0 K=2048 N=8192 bei 3 Spalten 101 -> 68 us, LM-Head 248144x2048 bei 5 Spalten 3.46 -> 2.33 ms, Markov-Head K=256 452 -> 281 us, IQ4_XS K=512 29 -> 16 us. Sweep ueber 11 Typen in `sweep-types.txt`.

Patch nur dieser Aenderungen: [source-changes.patch](benchmark-results/minicpm-v47-opt-20261025/source-changes.patch). Die uebrigen Arbeitsbaumaenderungen stammen aus frueheren Sessions.

## MiniCPM-Rezept

`config/llama/minicpm-v4.7-35b-a3b.yaml`: Tiering an (`LLAMA_ARG_NO_CPU_MOE` entfernt), statisches Heatprofil `workers/llama/assets/minicpm-v47-chat.csv` aus 44 Prompts (12 aus `scripts/hybrid_profile_corpus.jsonl`, 32 neue in `profile-corpus-extra.jsonl`), `LLAMA_EXPERT_S=40` (der Tier klemmt auf freien VRAM minus 512 MiB), ADAPT=0, keine Warm-Slots, Cold-first plus Defer, Phasen-Batching Prefill 2048 / Decode 64, DSpark aus.

- DSpark aus: mit Tiering und S=16 (mehr passt neben dem Draft-Kontext nicht) lag DSpark bei temp 1.0 unter Plain-Decode (35.8 vs 36.8 Token/s); ohne Draft passen S=40 (44.5 statt ~38 Token/s greedy). Mit den neuen MMVQ-Kerneln sank der Draft von 8.1 auf 6.8 ms, das reicht nicht.
- S-Kurve ohne Draft (greedy Go/Code): S=20 40.7, S=28 42.3, S=36 43.8, S=40 44.8. S=32 plus 8 Warm-Slots: 44.1. Peak-VRAM S=40: 5.27 GiB, mit 9k-Prompt 5.38 GiB.
- Verworfen: echtes CPU-Async (31.7 statt 34.4 Token/s), REUSE_ROWS/ACT_PARALLEL/DOWN_PREFETCH im Verify (+-0), Prefill-Ubatch unter 2048 (halbiert Prefill langer Prompts wegen der Expertenkopien ueber PCIe), `cuStreamWaitValue32` fuer einen vorab eingereihten GPU-Rest (Treiber meldet `CAN_USE_STREAM_MEM_OPS=0`).

## Andere Modelle

Die Ueberlappung (`LLAMA_EXPERT_COLD_FIRST=1`, `GGML_SCHED_DEFER_HOST_INPUTS=1`, ggf. `GGML_CUDA_ASYNC_HOST_COPY=1`) ist bitgleich; A/B mit dem neuen Build, greedy, Go/Code 256 Token:

| Rezept | ohne | mit | Gewinn |
| --- | ---: | ---: | ---: |
| nex-n2.5-mini-i1 | 35.36 | 41.98 | +18.7 % |
| mellum2.1-12b-a2.5b-thinking | 42.53 | 50.96 | +19.8 % (andere Rundung durch die Knotenreihenfolge, schon mit Cold-first allein) |
| flint | 37.01 | 40.18 | +8.6 % |
| qwen3.6-35b-a3b-hybrid | 38.21 | 39.31 | +2.9 % Plain; mit DFlash und Default-Sampling 3x3 Laeufe gegen das alte Paket: 44.22 -> 45.86 (+3.7 %) |
| hy-mt2-30b | 27.11 | 28.34 | +4.5 % |
| lfm2.5-24b-a2b | 36.02 | 37.50 | +4.1 % |
| holo4-35b-a3b | 40.27 | 39.23 | -2.6 %, nicht aktiviert (60 % Abdeckung plus Warm-Slots) |

Diese sechs Rezepte enthalten die Schalter. Kolibri wurde nicht gemessen und bleibt unveraendert. Die MMVQ-Aenderung wirkt fuer alle Turing-Rezepte: Qwen-Plain 37.47 -> 38.21 (kleines K bei heissen Experten), Qwen-DFlash-Draft 5.9 -> 5.25 ms. Speculative-Laeufe mit unterschiedlichen Tokenfolgen sind wegen der Akzeptanz nur ueber mehrere Wiederholungen vergleichbar.

## Pruefungen und Installation

- `test-backend-ops` CUDA0: MUL_MAT 1177/1177, MUL_MAT_ID 863/863, TOP_K, ARGMAX, ARGSORT bestanden. Eigener CUDA/CPU-Vergleich mit ungeraden Zeilenzahlen (10 Typen, K 256/512/2048, 1-8 Spalten): neue und alte Bibliothek mit identischem schlechtestem NMSE 5.6e-4.
- Defer/Prelaunch aendert keine Tokens (MiniCPM, Qwen, Nex, Hy-MT2, Holo4, Flint, LFM jeweils identische Hashes).
- Installiert mit `install.py` (Backups, atomarer Austausch, `ai-routerd -check`, `go test ./internal/config/`): `libggml-base`, `libggml-cpu`, `libggml-cuda` (RUNPATH `$ORIGIN`), `libllama`, `ORIGIN.txt`, Heatprofil, 7 Rezepte und die angepassten MiniCPM-Pruefungen in `config_test.go`. `go test` scheiterte schon vorher an `flint routing`; sonst keine Fehler. Rollback: `python3 benchmark-results/minicpm-v47-opt-20261025/install.py --rollback` bei gestopptem Dienst.
- agollm laeuft wieder; Live-Anfrage an MiniCPM-V 4.7 lud die Bibliotheken aus `workers/llama`, danach wurde ling-tiny vorgeladen.
- Startskripte: neues `start-minicpm-v47-35b.sh` (spiegelt das agollm-Rezept, Profil `profiles/minicpm-v47-chat.csv`, gleiche Tokens wie das Rezept). Cold-first und Defer stehen mit Default-, Validierungs-, Export- und Anzeigelogik in `start1660.sh`, `start-nex-n25-mini-i1.sh`, `start-nex-n25-mini.sh`, `start-hy-mt2-30b.sh`, `start-ornith.sh`, in `start-flint.sh`, im Qwen-Preset von `router1660.sh` und in `tools/turbollm/env/gtx1660.env`. Zusaetzlich ueber die Startskripte gemessen (greedy, DFlash wo konfiguriert): Nex ohne i1 32.28 -> 35.35 (+9.5 %), Ornith 42.89 -> 44.84 (+4.5 %), Gemma4 26B 33.56 -> 33.18 (-1.1 %, nicht aktiviert). Mit DFlash aendern sich die Tokens schon durch Cold-first allein (Knotenreihenfolge); Defer aendert sie nicht. Kolibri und die Pascal-Skripte sind unveraendert.
- agollm-Tests: zwei veraltete Flint-Erwartungen (Routing 40/114, Fused Gate/Up an) und ein Test mit dem geloeschten Rezept `spark-x2.5-4b` sind nachgezogen; `go test ./...` besteht.
- Benchmarks mit kaltem Page-Cache (nach anderen grossen Modellen) sind deutlich langsamer (36 statt 45 Token/s); alle Zahlen oben mit warmem Cache.

Nachweise: [Laeufe](benchmark-results/minicpm-v47-opt-20261025/runs/), [Messwerkzeug mbench.py](benchmark-results/minicpm-v47-opt-20261025/tools/), [MMVQ-Sweeps](benchmark-results/minicpm-v47-opt-20261025/sweep-types.txt), [Installation](benchmark-results/minicpm-v47-opt-20261025/deployment.json), [Profile](benchmark-results/minicpm-v47-opt-20261025/profiles/).

---

# Flint-Optimierung vom 2026-10-25

**Ergebnis: rund +1.6 bis +1.7 Token/s; das Ziel von +5 Token/s ist nicht erreicht.** Die geprueften CPU-/CUDA-Aenderungen sind im Hauptbuild, in den gemeinsamen agollm-Bibliotheken und im Flint-Startprofil installiert. Kontextgroesse, F16-KV und Modellquantisierung bleiben erhalten.

| Kontrollierter Vergleich | Referenz Token/s | Optimiert Token/s | Gewinn |
| --- | ---: | ---: | ---: |
| Go, bisheriger Prefill, A/B/B/A | 38.101 | 39.817 | +1.716 / +4.50% |
| Go, CPU-Experten-Prefill, A/B | 38.463 | 40.036 | +1.572 / +4.09% |
| Cafe, CPU-Experten-Prefill, A/B | 37.830 | 39.516 | +1.686 / +4.46% |

GTX 1660 Ti Mobile und Ryzen 7 4800H, 64512 Kontext, Batch/UBatch 512, acht CPU-Threads, F16-KV, unveraendertes Heatprofil und effektiv 15 Hot-Slots. Je Prozess zwei Warmups mit 256 Tokens, danach drei Messungen mit 256 Tokens, Greedy/Seed 42, Prompt-Cache aus. A/B verwendet Prozessmediane; A/B/B/A den Mittelwert der beiden Prozessmediane je Variante. Alle gemessenen Flint-Anfragen hatten null physische Reads. Die beiden neuen A/B-Paare sind keine breite Workload-Studie.

Innerhalb jeder Vergleichsreihe stimmen die Tokenarrays exakt ueberein. CPU-Prefill erzeugt beim Go-Prompt eine andere Sequenz als der bisherige GPU-Experten-Prefill; diese beiden Arbeitslasten werden nicht gegeneinander als tokenidentischer Gewinn gerechnet. Die kurzen Ausgabesequenzen ersetzen keine umfassende Qualitaetsbewertung. Der regulaere Produktionsbuild wurde separat geprueft: Go 40.139, Cafe 39.430 Token/s als Mediane, alle sechs Antworten tokenidentisch zur jeweiligen CPU-Prefill-Referenz. Diese spaeteren Werte sind Validierung, kein zusaetzlicher A/B-Gewinn.

## Uebernommene Aenderungen

- IQ4_XS auf AVX2: Nibble-Indizes werden vor dem 256-Bit-Shuffle zusammengefasst. Die Float-Akkumulation bleibt unveraendert. Die direkten Dot-Product-Mikrotests verbessern sich um etwa 6-8%; dieser Wert wird nicht zum Modellgewinn addiert.
- Q8_0-MMVQ mit Fusion und einer Token-Spalte: optional vier Ausgabezeilen je Block auf Turing. IDs, Small-K und unpassende Restzeilen behalten ihren bisherigen Pfad. `GGML_CUDA_MMVQ_Q8_FUSED_NCOLS1_ROWS` ist standardmaessig aus; Flint setzt `4`.
- Quantisierte dichte MMVQ/GLU-Fusion darf mit `GGML_CUDA_MMVQ_INPUT_ALIAS=1` ihren zuvor vollstaendig in Q8-Zwischenspeicher kopierten F32-Eingang als Ausgabespeicher wiederverwenden. Die Ausnahme gilt nur fuer diese bereits gepruefte Drei-Operator-Fusion. Andere Alias-Pruefungen bleiben aktiv; der Schalter ist standardmaessig aus.
- Flints statisches Heatprofil aktiviert die getestete Kombination aus gemeinsamen Hot-IDs, entfallender statischer Synchronisation, asynchronem D2H, Down-Prefetch 4, paralleler Aktivierung und der bereits typgeprueften CPU-Gate/Up-Fusion. Der Gesamtgewinn misst diese Kombination; nicht jeder einzelne Optionsbeitrag ist isoliert nachgewiesen.

Scheduler-Splitting, GPU-Shared-FFN, CPU-Chunk 128, sechs Threads und weitere MMVQ-Varianten brachten keinen ausreichenden Modellgewinn. Q8-KV aenderte die Ausgabetokens und wurde nicht uebernommen. Fehlerhafte Heat-Trainings wurden verworfen; es wurde kein daraus abgeleitetes Heatprofil installiert.

## Vorhandener Prefill-Fehler

Der unveraenderte Ausgangsbuild erzeugte beim Cafe-Prompt und bei weiteren kurzen Anfragen nur wiederholte `!` (Token 0). Diese Laeufe sind als Geschwindigkeitsnachweis ausgeschlossen. `GGML_OP_OFFLOAD_MIN_BATCH=1024` umgeht den Fehler bei UBatch 512, indem der Scheduler die CPU-Expertenoperationen nicht zusaetzlich auf CUDA auslagert. Andere GPU-Berechnungen einschliesslich Flash Attention bleiben aktiv. Der genaue fehlerhafte Kernel ist nicht nachgewiesen; dies ist ein Konfigurations-Workaround. Bei UBatch >= 1024 kann der problematische Offload wieder greifen.

Ein kurzer Kontrollprompt antwortete damit wieder sinnvoll; seine Prefill-Zeit sank von etwa 2.2 auf 0.59 Sekunden. Die beiden gueltigen A/B-Reihen verwenden den Workaround auf beiden Seiten. Die Auswertung trennt Prompt/Prefill-Referenzen und verwirft kollabierte Ausgaben, unvollstaendige Tokenfolgen sowie Diagnose-/Trainingslaeufe.

## Build, Tests und Integration

`ninja -C build-main-sm75 -j2 ggml-cpu ggml-cuda` hat den regulaeren Build aktualisiert; danach gibt es keine ausstehenden Schritte fuer diese Targets. Die gemeinsamen agollm-Bibliotheken wurden aus denselben Objekten mit `RUNPATH=$ORIGIN` verlinkt. Die vier direkt auf den Hauptbuild und die 14 auf `workers/llama` verweisenden Rezepte erhalten damit die verfuegbaren Bibliotheksverbesserungen. Nur Flint aktiviert die neuen CUDA-Schalter. Alte ungenutzte Builds sowie Pascal/Vulkan wurden nicht umgebaut.

Hauptbuild und agollm-Paket bestehen jeweils 12856 bitgleiche IQ4-Vergleiche und die zehn CUDA-Alias-/Replay-Faelle gegen die Referenz. Der CPU-MoE-Test mit mehreren Threadzahlen besteht ebenfalls. Compute Sanitizer meldet am Hauptbuild null Speicherfehler; die separat geprueften, erwarteten `cudaGraphExecUpdateFailure`-Rueckfaelle wurden bei diesem Speicherlauf von der API-Fehleranzeige ausgenommen. Die vorherigen MMVQ-Tests umfassen 149 Shapes mit Typ-, Fusions- und Restzeilenkontrollen. Ein Qwen-Regressionstest mit dem neuen agollm-Paket erzeugt dieselben 512 Token-IDs wie die alte Referenz.

`start-flint.sh` ist mit/ohne Heat und geerbten Tuningvariablen geprueft. Seine Voreinstellung bleibt 8192 Kontext; die Geschwindigkeitszahlen oben gelten fuer das agollm-Profil mit 64512 Kontext. agollm-Konfigurationspruefungen vor/nach dem atomaren Austausch bestehen. Das Flint-Rezept enthaelt die getesteten Optionen und aktualisierte Schaetzwerte von 40 Decode-/114 Prefill-Token/s. Bibliotheken, Rezept und ORIGIN sind gesichert; der Installer bietet einen geprueften Rollback. Kein Commit oder Push.

agollm laeuft wieder mit Flint. Die Anfrage nach `2 + 2` ueber den Router antwortet mit `4`. Router, LLM und Embedding melden HTTP 200. Prozessumgebung, gemappte Bibliothekspfade und SHA256 stimmen mit dem geprueften Produktionsbuild ueberein; es werden keine Benchmarkbibliotheken geladen. Die bestehenden `free_vega`-Regeln duerfen andere unbeschaeftigte Worker weiterhin pausieren.

Nachweise: [Vergleiche und Tokenpruefungen](benchmark-results/flint-opt-20261025/cpu-prefill-comparison.json), [ABBA](benchmark-results/flint-opt-20261025/final-abba.json), [ausgeschlossene Laeufe](benchmark-results/flint-opt-20261025/model-results-rejected.json), [Produktions-Modelltests](benchmark-results/flint-opt-20261025/final/model-validation.json), [Operatoren und Memcheck](benchmark-results/flint-opt-20261025/final/main-operators.json), [Qwen-Regression](benchmark-results/flint-opt-20261025/final/qwen-regression.json), [Installation und Backups](benchmark-results/flint-opt-20261025/final/deployment.json), [Live-Pruefung](benchmark-results/flint-opt-20261025/final/live-validation.json).

---

# Integration in agollm und Startskripte vom 2026-10-25

**Die getesteten CUDA-Verbesserungen sind jetzt produktiv integriert.** `build-main-sm75` wurde mit dem regulaeren Ninja-Target `ggml-cuda` aktualisiert: nur `mmvq.cu.o`, die CUDA-Bibliothek und ihre Symlinks wurden neu erzeugt. Ein erneuter Ninja-Aufruf meldet keinen ausstehenden Build. agollm verwendet den aktualisierten Hauptbuild direkt fuer Dory1, Flint, Nemotron Bolt und Spark 2.6; die anderen 14 LLM-Rezepte verwenden die ebenfalls aktualisierte Bibliothek unter `workers/llama`.

Die agollm-Bibliothek wurde aus denselben regulaeren Objekten mit `RUNPATH=$ORIGIN` verlinkt und als echte Datei installiert. Sie hat keine Abhaengigkeit von den Benchmark-Bibliotheken. Die bisherigen Dateien sind gesichert, `workers/llama/ORIGIN.txt` dokumentiert die Aktualisierung. Im Qwen-Rezept stehen die beiden neuen `ROWS=4`-Werte ausdruecklich; bei den anderen Rezepten greifen die neuen Bibliotheksdefaults. Der unsichere CPU-Kandidat wurde nicht installiert.

14 Turing-Startskripte, die drei Presets von `router1660.sh` und das TurboLLM-Profil `gtx1660.env` enthalten die neuen Schalter inklusive der jeweils vorhandenen Export-, Validierungs- und Anzeigelogik. `start-flint.sh` bereinigt die neuen Variablen wie die vorhandenen Overrides. Weitere Starter ohne expliziten Tuningblock verwenden denselben aktualisierten Hauptbuild. Insgesamt wurden 17 Skript-/Profildateien angepasst. `start.sh`, `start1080.sh` und Ling1080 verwenden den Pascal-Pfad und bleiben unveraendert. Nicht produktiv referenzierte alte Buildvarianten sowie Vulkan-/CPU-Builds wurden nicht mit einer fremden CUDA-Bibliothek vermischt.

Pruefungen nach dem regulaeren Neubau und der Installation:

- Hauptbuild und vorbereitetes agollm-Paket: jeweils 76 Operatorfaelle bitgleich zur Referenz; 64 weitere Compute-Sanitizer-Faelle ohne Fehler. Ein Qwen-Test mit dem Installationspaket erzeugte dieselben 512 Token-IDs wie die Referenz.
- 32 Shell-Dateien bestehen `bash -n`; simulierte Starts pruefen Turing `4/4`, getrennte Pascal-Einstellungen und Flints Umgebungsbereinigung. `git diff --check` ist sauber.
- agollm-Konfigurationspruefung vor/nach der Installation erfolgreich. Das Audit von 153 Dateien bestaetigt ausschliesslich die erwarteten CUDA-/Qwen-Aenderungen; alle 18 Assets und alle anderen LLM-Laufzeitbibliotheken bleiben unveraendert. CUDA-SONAME und Abhaengigkeiten bleiben kompatibel.
- Live-Anfragen ueber agollm: Qwen antwortet mit `1 2 3 4 5 6 7 8 9 10`; beide neuen MMVQ-Pfade melden vier Zeilen im Laufzeitprotokoll. Danach antwortet das Standardmodell Ling mit `OK`. Die geladenen CUDA-Dateien stimmen nach Pfad, Inode und SHA256 mit der Installation ueberein; kein Benchmarkverzeichnis wird geladen.

agollm ist wieder gestartet und verwendet zum Abschluss das normale Standardmodell `ling-tiny`. Router, LLM und Embedding melden HTTP 200. Qwens bestehende `free_vega`-Regel hat die unbeschaeftigten ASR-/Decision-/TTS-/Vision-Worker planmaessig pausiert; sie starten beim naechsten entsprechenden Auftrag wieder. Backups, Build-/Installationsmanifest, Skriptpatches und Validierung: [mmvq-integration-20261025](benchmark-results/mmvq-integration-20261025/), insbesondere [deployment.json](benchmark-results/mmvq-integration-20261025/deployment.json), [agollm-integration-audit.json](benchmark-results/mmvq-integration-20261025/agollm-integration-audit.json), [live-validation.json](benchmark-results/mmvq-integration-20261025/live-validation.json) und [final-runtime.json](benchmark-results/mmvq-integration-20261025/final-runtime.json). Kein Commit oder Push.

---

# Kandidatenvergleich und CUDA-Verbesserung vom 2026-10-25

**Ergebnis:** Zwei CUDA-MMVQ-Pfade wurden implementiert, getestet und in den Quellcode uebernommen. Vier Ausgabezeilen pro Block steigern den Durchsatz der betroffenen Operatoren um rund 9-23%. Im kontrollierten Qwen-Modellvergleich steigt Decode von 45.539 auf 46.085 Tokens/s, also um 0.546 Tokens/s beziehungsweise 1.20%. Der CPU-Vierzeilenversuch bleibt separat: Sein positiver Nex-Modellwert ist wegen gegenlaeufiger Mikrotests und unterschiedlicher Temperaturen noch nicht belastbar.

Artefakte, Referenz-/Kandidatenquellen, Buildkommandos, Rohdaten und Auswertungsskripte liegen lokal unter [benchmark-results/perf-candidates-20261025](benchmark-results/perf-candidates-20261025/). Das Verzeichnis ist ignoriert. Dauerhaft geaendert wurden in dieser Fortsetzung nur `ggml/src/ggml-cuda/mmvq.cu` und diese Dokumentation; vorhandene fremde Aenderungen bleiben erhalten. Der getestete finale Build liegt in `final-bin`. Regulaere Build- und agollm-Binaries wurden nicht ersetzt.

## Plan und Auswahlkriterien

1. Q8_0 mit fuenf Spalten und Q6_K mit vier Spalten auf realen Qwen-/DFlash-Matrixgroessen pruefen. Eine, zwei und vier Ausgabezeilen pro Block vergleichen; Warpzahl, Quantisierung und Reduktionsreihenfolge unveraendert lassen.
2. Im CPU-Kaltpfad vorhandene Q4_K-/Q6_K-Vierzeilenroutinen fuer die Down-Projektion bei genau einer Token-Spalte pro Experte ausprobieren. Chunkgrenzen, Prefetch-Adressen, Akkumulation und skalare Restzeilen erhalten.
3. Zuerst Referenzwerte, bitweise Ausgaben und Randfaelle pruefen. Danach residente Operatoren mit Warmup und wechselnder Reihenfolge messen, anschliessend vollstaendige Modelle in A/B/B/A-Reihenfolge.
4. Nur nachvollziehbare Verbesserungen uebernehmen. Kandidaten mit widerspruechlichen Messungen separat lassen; der finale Neubuild muss mit den neuen Defaults und den Rueckfallschaltern erneut bestehen.

## Uebernommene CUDA-Aenderung

Die vorhandenen MMVQ-Templates verarbeiten nun im Turing-Pfad standardmaessig vier Ausgabezeilen pro Block fuer dichtes Q8_0/ncols=5 und Q6_K/ncols=4. Q8 behaelt zwei Warps, Q6 vier Warps. IDs werden ausgeschlossen; der Q6-Pfad schliesst Fusion aus, das bestehende Fusion-Verhalten von Q8 bleibt erhalten. Bei einer Zeilenzahl, die nicht durch vier teilbar ist, bleibt der bisherige Tabellenpfad aktiv. Andere Typ-/Spaltenkombinationen bleiben unveraendert.

Die neuen Schalter `GGML_CUDA_MMVQ_Q8_NCOLS5_ROWS` und `GGML_CUDA_MMVQ_Q6_K_NCOLS4_ROWS` haben jeweils Default `4`. Mit `0` wird der bisherige Tabellenpfad mit zwei Zeilen verwendet; `1` ist fuer Vergleichstests verfuegbar. Die gemessene Einzeilenvariante ist auf dieser GPU langsamer. Die A/B-Kandidaten aktivierten `4` ausdruecklich; der finale Build wurde danach ohne diese beiden Umgebungsvariablen geprueft. Patch gegen den Ausgangszustand: [mmvq-final.patch](benchmark-results/perf-candidates-20261025/mmvq-final.patch).

## CUDA-Operatorbenchmarks

GTX 1660 Ti Mobile, SM75, identische Release-/CUDA-Compileoptionen und uebrige Objekte. Acht Prozesse: Referenz, eine Zeile, vier Zeilen, deaktivierter Kandidat, danach umgekehrte Reihenfolge. Pro Shape 500 ms Warmup und sieben Stichproben mit je 500 Berechnungen. CUDA-Graphen waren fuer diese Messung abgeschaltet. Gewichtserzeugung, Upload und Ausgabekopien liegen ausserhalb der Messzeit. Gemessen wird der residente Backend-Graph einschliesslich Aktivierungsquantisierung und Aufrufaufwand, keine isolierte CUDA-Kernelzeit.

Werte sind Mediane der beiden Prozessmediane; K ist die Eingabedimension, M die Ausgabezeilenzahl.

| Typ / Spalten | K | M | Referenz us | Vier Zeilen us | Durchsatzgewinn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 / 5 | 2048 | 512 | 9.829 | 9.027 | +8.9% |
| Q8_0 / 5 | 2048 | 4096 | 61.552 | 50.759 | +21.3% |
| Q8_0 / 5 | 2048 | 8192 | 119.560 | 97.199 | +23.0% |
| Q8_0 / 5 | 512 | 2048 | 12.343 | 11.010 | +12.1% |
| Q8_0 / 5 | 4096 | 2048 | 59.203 | 48.321 | +22.5% |
| Q6_K / 4 | 2048 | 248320 | 3446.130 | 2926.989 | +17.7% |
| Q6_K / 4 | 2048 | 1024 | 17.691 | 14.577 | +21.4% |
| Q6_K / 4 | 6144 | 2048 | 78.740 | 67.563 | +16.5% |

Auf allen acht Zielgroessen ist auch der langsamere Vierzeilenprozess schneller als der schnellere Prozess des deaktivierten Kandidaten. Eine Zeile verliert auf allen Zielgroessen. Die unveraenderten Q8-Kontrollen mit drei/sechs Spalten liegen gegen den deaktivierten Kandidaten innerhalb 0.5%. Die Q6-Kontrollen schwanken staerker; der unveraenderte Sechsspaltenpfad zeigt sogar rund 7.7% mehr Laufzeit. Kleine Operatorunterschiede sind deshalb nicht als belastbare Codeeffekte zu werten. Zwei Prozesse pro Variante liefern keine enge statistische Absicherung. Einzelwerte und Kontrollen: [cuda-perf-analysis.csv](benchmark-results/perf-candidates-20261025/cuda-perf-analysis.csv).

## Modellvergleich

Je Modell vier neue Serverprozesse in A/B/B/A-Reihenfolge, zwei Warmups mit je 256 Tokens und drei Messanfragen pro Prozess. Gleicher lokaler Go-Prompt, Chatvorlage, Greedy und Seed 42. Qwen: 507 Prompt-/512 Ausgabetokens, S20/W8, `LLAMA_DFLASH_ADAPTIVE=0` fuer eine feste Draft-Obergrenze. Nex: 509 Prompt-/256 Ausgabetokens, unveraendertes Rezept. Nur die jeweils untersuchte CPU- oder CUDA-Bibliothek wurde ausgetauscht; geladene Bibliotheken und Hashes sind dokumentiert.

| Versuch | Referenz-Prozessmediane TPS | Kandidaten-Prozessmediane TPS | Medianvergleich | Entscheidung |
| --- | --- | --- | --- | --- |
| Qwen, CUDA vier Zeilen | 45.581 / 45.497 | 46.099 / 46.072 | 45.539 -> 46.085, +1.20% | CUDA-Aenderung uebernommen |
| Nex, CPU Down vier Zeilen | 40.308 / 40.751 | 41.617 / 41.548 | 40.529 -> 41.582, nominell +2.60% | Noch nicht uebernommen |

Alle 24 Messanfragen erzeugten die vollstaendige angeforderte Tokenzahl. Token-IDs und Text-Hashes stimmen fuer denselben Anfrageindex ueber alle vier Prozesse exakt ueberein. Qwen erzeugt zwischen Anfrageindex 1/2/3 unterschiedliche Tokenfolgen; verglichen werden deshalb nur entsprechende Indizes. Qwen hatte waehrend der Messanfragen keine physischen Reads. CPU-Temperaturen lagen dort als Stichproben bei 90.25-96 C, GPU bei 59-66 C. Die Aussage bezieht sich auf diesen Prompt und die feste Draft-Obergrenze, nicht auf beliebige Modelle, Prompts oder adaptive DFlash-Entscheidungen.

Der finale CUDA-Build wurde mit unveraenderter fester Draft-Obergrenze, aber ohne die beiden neuen Zeilenschalter erneut mit drei Qwen-Anfragen validiert. Alle drei Tokenfolgen stimmen mit der Referenz ueberein. Seine 46.262 / 46.954 / 47.967 Tokens/s sind ein separater Validierungslauf und werden nicht in den A/B/B/A-Gewinn eingerechnet. Details: [model-analysis.json](benchmark-results/perf-candidates-20261025/model-analysis.json) und [final-validation.json](benchmark-results/perf-candidates-20261025/final-validation.json).

## CPU-Kandidat bleibt experimentell

Der CPU-Versuch nutzt vorhandene Q4_K-/Q6_K-Vierzeilenroutinen nur fuer `cne1 == 1` auf AVX2. Die Mikrobenchmarks messen den vollstaendigen MOE_COLD-Graph mit persistentem Acht-Thread-Pool, Shape 2048/512/2048 und 256 Experten. Der wechselnde Expertenpool umfasst 432 beziehungsweise 498 MiB; vier/acht aktive Experten werden rotiert. Ein separater Wiederholungsmodus haelt die IDs fest, garantiert aber keine L3-Residenz. Je Fall A/B/B/A, sieben Stichproben mit 256 Graphberechnungen pro Prozess; Vorbereitung ausserhalb des Timers.

| Down-Typ | Aktive Experten | Wechselnde Experten: Durchsatzaenderung | Wiederholte Experten: Durchsatzaenderung |
| --- | ---: | ---: | ---: |
| Q4_K | 4 | +1.36% | -1.57% |
| Q4_K | 8 | -1.01% | -2.16% |
| Q6_K | 4 | -2.94% | -3.73% |
| Q6_K | 8 | -0.74% | -4.41% |

Die Ausgaben und Routingzaehler sind in allen 32 Prozessen identisch. Der positive Nex-Modellwert passt nicht zu diesen ueberwiegend negativen Operatorwerten. Zusaetzlich hatte die erste Nex-Referenz 446464 physisch gelesene Bytes, und die letzte Referenz war mit 93.25-95 C deutlich waermer als die Kandidaten mit etwa 87-91 C. Die letzte Referenz schwankte zwischen 39.697 und 41.751 Tokens/s. Daraus wird kein gesicherter CPU-Speedup abgeleitet. Vor einer Uebernahme waere eine erneute Modellmessung mit vergleichbaren CPU-Temperaturen/Takten und anschliessender Phasenmessung erforderlich. Patch und Rohdaten bleiben unter `ggml-cpu-downrows4.patch` und [cpu-perf-analysis.csv](benchmark-results/perf-candidates-20261025/cpu-perf-analysis.csv) erhalten; die Produkt-CPU-Quelle ist unveraendert.

## Korrektheit und Abschluss

- CUDA: 76 Faelle je anfaenglicher Variante, darunter reale Shapes, Zeilenreste, gepaddete Eingaben, Bias und unveraenderte Kontrollpfade. Alle 228 Vergleiche gegen die Referenz sind bitgleich. Zusaetzlich Stichproben gegen CPU-dequantisierte Skalarprodukte; maximale NMSE 0.000393565 bei Grenze 0.0005. Alle 84 Vergleiche der Performance-Ausgaben sind ebenfalls bitgleich.
- Compute Sanitizer: je 64 Randfaelle fuer Referenz, eine Zeile und vier Zeilen ohne Speicherfehler. Die lokale Debian-Installation benoetigt einen gemeinsamen Suchpfad fuer Libraries und TreeLauncher-Hilfsprogramme; lokale Symlinks beheben den Startfehler ohne Systemaenderung.
- CPU: 140 Faelle bei jeweils 1/2/4/8 Threads pro Variante, zusammen 1120 Graphlaeufe. Q4/Q5/Q6, 1/3/9 Tokens, kalte/gemischte/heisse Auswahl, Optimierungsschalter, Prefetch und Restzeilen; Ausgaben bitgleich.
- Finaler CUDA-Neubuild: 76 Faelle mit Defaults, 76 mit aktivierten CUDA-Graphen und 76 mit Rueckfallschaltern, jeweils bitgleich. Weitere 64 Sanitizer-Faelle ohne Fehler und drei vollstaendige tokenidentische Qwen-Anfragen. Keine Compilerwarnungen; `git diff --check` sauber.

Alle eigenen Benchmarkserver sind beendet. agollm bleibt gestoppt; die Abschlusskontrolle zeigt 1 MiB GPU-Belegung, 5748 MiB frei, 0% Auslastung und keine CUDA-Prozesse. Kein Commit, Push oder Deployment. Der Quellcode nutzt die neuen Defaults beim naechsten Build; der gepruefte separate Build ist bereits in `benchmark-results/perf-candidates-20261025/final-bin` verfuegbar.

---

# Optimierungsrunde vom 2026-10-25

**Ergebnis:** Kein belastbarer allgemeiner Modell-Speedup nachgewiesen. Ein kleiner CPU-Fix beschleunigt den leeren Expertenpfad, verbessert Nex aber nicht und wurde zurueckgenommen. Wiederverwendete Threadpools zeigen eine kleine positive Tendenz, die bei der beobachteten Streuung noch keine Produktionsaenderung rechtfertigt. Der aktuelle Trace grenzt zwei bisher nicht abgestimmte CUDA-MMVQ-Pfade als naechste konkrete Kandidaten ein.

Die Experimente und eingefrorenen Binaries liegen lokal unter [benchmark-results/perf-review-20261025](benchmark-results/perf-review-20261025/). Dieses Verzeichnis ist ignoriert und wird nicht automatisch mit dieser Dokumentation versioniert. Bestehende fremde Arbeitsbaumaenderungen wurden erhalten. Kein Commit, Push oder Deployment; die regulaeren Build- und agollm-Binaries wurden nicht ersetzt.

## Messgrundlage dieser Runde

- Ryzen 7 4800H, 8 Kerne/16 Threads, GTX 1660 Ti Mobile mit 6 GiB, Treiber 595.84. agollm wurde vor den Messungen per systemd gestoppt; seine Argumente, relevanten Umgebungsvariablen und geladenen Bibliotheken sind in `agollm-before.json` gesichert.
- Ausgangspunkt sind die aktuellen lokalen Binaries aus `build-main-sm75/bin` und die agollm-Rezepte. Laufzeitdateien wurden nach `frozen-bin` kopiert und gehasht. CPU-Referenz und Kandidat verwenden identische Compile-/Linkoptionen und identische uebrige Objekte; der Referenzquelltext von `ggml-cpu.c` entsprach vor der Runde HEAD. Geladene Bibliotheken werden pro Modelllauf dokumentiert.
- Vorhandener Rezept-Runner aus der Oktober-Runde, gleicher lokaler Go-Prompt mit jeweiliger Chatvorlage. Greedy, Seed 42, kein Promptcache-Reuse. In den normalen Serien zwei Warmups und drei Messanfragen pro Prozess. Nex/Ling jeweils 256 generierte Tokens, Qwen 512. Warmup: Nex/Qwen 256, Ling 128 Tokens.
- Nex: 509 Prompt-Tokens, S24/W0, acht Threads, keine Spekulation. Ling: 575 Prompt-Tokens, bestehendes GPU-Rezept. Qwen: 507 Prompt-Tokens, S20/W8, DFlash; fuer die Kontrollmessung `LLAMA_DFLASH_ADAPTIVE=0`. Beim Qwen-Kontrolllauf war zusaetzlich der JSON-Statistikexport angefordert; W8 erforderte bereits die zaehlerbasierte Tier-Aktualisierung. Phasen-Timing war dabei aus.
- Temperatur-/Taktsnapshots und physische Prozess-Reads sind gespeichert. CPU-Temperatur und Takte sind nicht fest geregelt. Einzelmessungen ueberlappen; wenige aufeinanderfolgende Wiederholungen sind kein statistisch abgesicherter Leistungsnachweis.

## Gemessener Modell-Durchsatz

Alle Werte sind Decode-Tokens/s aus den Server-Timings, ohne Promptverarbeitung. Die Zeilen nennen jeweils den Median eines Prozesses.

| Modell / Versuch | Median Tokens/s | Einzelwerte Tokens/s | Bewertung |
| --- | ---: | --- | --- |
| Ling, bestehendes Rezept | 133.506 | 133.506 / 133.568 / 132.936 | Referenz |
| Ling, ngram-Spekulation aus | 133.176 | 133.176 / 133.191 / 133.098 | Kein Vorteil; identische Tokenfolge |
| Nex, Referenz A | 41.865 | 41.003 / 41.877 / 41.865 | Vor dem CPU-Fix |
| Nex, leerer CPU-Pfad mit Fruehausstieg | 40.188 | 40.167 / 40.188 / 41.954 | Kein Modellgewinn |
| Nex, Referenz B | 41.034 | 41.034 / 41.032 / 41.811 | Rueckvergleich zum CPU-Fix |
| Nex, OpenMP auf physische Kernplaetze gebunden | 41.047 | 41.092 / 39.520 / 41.047 | Kein belegter Gewinn |
| Nex, persistenter Pool mit OpenMP | 42.103 | 42.103 / 41.918 / 42.131 | Kleine positive Tendenz |
| Nex, persistenter Pool mit nativem CPU-Executor | 41.993 | 41.993 / 42.142 / 39.821 | Kein klarer Vorteil gegen OpenMP |
| Nex, Referenz C | 41.182 | 41.996 / 41.182 / 40.576 | Rueckvergleich nach den Pool-Versuchen |
| Qwen, feste DFlash-Obergrenze | 44.802 | 44.585 / 44.802 / 46.108 | Kontrollmessung, kein A/B-Codegewinn |

Alle 21 vollstaendigen Nex-Messanfragen dieser Vergleichsserien erzeugten exakt dieselben 256 Token-IDs. Auch Ling ist mit/ohne Spekulation tokenidentisch. Die Qwen-Anfragen erzeugen untereinander unterschiedliche Tokenfolgen trotz identischem Sampling und deaktivierter zeitbasierter Draft-Anpassung; daraus folgt keine tokenkontrollierte Vergleichsgrundlage fuer einen spaeteren Kandidaten.

Die Referenz-Promptgeschwindigkeiten lagen im Median bei rund 1046 Tokens/s fuer Ling, 152 fuer Nex und 135 fuer Qwen. Rohdaten inklusive I/O, Hashes, Temperaturen und vollstaendiger Einstellungen: [model-results.json](benchmark-results/perf-review-20261025/model-results.json) und die jeweiligen Laufverzeichnisse.

Ein erster Nex-Versuch mit angeforderten 512 Tokens stoppte wegen Wiederholungen nach 394 Tokens. Er ist als `nex-baseline-a` erhalten, aber aus dem Codevergleich ausgeschlossen. CPU-Phasenmessungen und Nsight-Laeufe sind ebenfalls keine normalen Durchsatzreferenzen.

## Kleine CPU-Aenderung getestet und verworfen

`MOE_COLD` wurde nach seiner ersten Barriere beendet, wenn kein ausgewaehlter Experte auf der CPU berechnet werden musste. Nullausgabe, Routingzaehler, Hooks und die gemeinsame Threadentscheidung waren dabei erhalten. Die ersten Gate/Up- und Down-Schleifen sowie weitere Barrieren entfielen.

Der isolierte Mikrobenchmark nutzte persistente Pools, 128 Experten, acht ausgewaehlte IDs, 1/3 Tokens und 1/8 Threads. Vier Prozesse in A/B/B/A-Reihenfolge, jeweils 200 Warmups und drei Stichproben zu 2000 Graphberechnungen je Fall. Bei acht Threads sank der leere Pfad mit einem Token von 5.367 auf 4.300 us, mit drei Tokens von 5.851 auf 3.959 us. Ueber alle leeren Faelle lag die Latenzersparnis bei etwa 20-39%. Outputs und Zaehler-Hashes stimmen in allen Faellen ueberein.

Das ist ein Spezialfall von etwa 1-2 us Ersparnis, keine entsprechende Modellbeschleunigung. Der Kontrollfall mit einem kalten Experten zeigte teilweise 2.5-3% hoehere gepoolte Mediane und schwankende Wiederholungen. Im Nex-A/B/A gab es keinen Gewinn. Deshalb sind Produktcode und Testaenderung zurueckgenommen; [allhot-experiment.patch](benchmark-results/perf-review-20261025/allhot-experiment.patch) und [allhot-summary.json](benchmark-results/perf-review-20261025/allhot-summary.json) erhalten den Versuch.

Vor dem Verwerfen bestanden 256 vollstaendige MOE-Graphpruefungen mit/ohne Read-ahead: kalte/gemischte/heisse Auswahl, nicht ausgewaehlte kalte Experten, mehrere Token-/Threadzahlen, exakte Routingzaehler, Nullausgaben und Profilzaehler. Der Mikrobenchmark ist kein direkter Ersatz fuer das Serververhalten, weil der unveraenderte Server keinen persistenten Pool anhaengt.

## CPU-Platzierung und Pool-Lebensdauer

`OMP_PLACES=cores`, `OMP_PROC_BIND=spread`, `OMP_DYNAMIC=false` verteilten die acht OpenMP-Worker tatsaechlich auf die acht Kernplaetze. Beobachtete Masken waren `0-1`, `2-3`, ..., `14-15`. Allerdings erbten viele Hilfsthreads den ersten Kernplatz. Im Modellversuch ergab sich kein Geschwindigkeitsvorteil; das Rezept wurde nicht geaendert.

Der Server ruft derzeit `llama_attach_threadpool` nicht auf. `ggml_graph_compute` erzeugt deshalb pro CPU-Graph eine temporaere Pool-Verwaltung. OpenMP selbst kann seine Worker weiterverwenden. Ein blosses Abschalten von OpenMP waere keine sinnvolle Optimierung: Ohne angehaengten Pool wuerde der native Pfad immer wieder Threads erzeugen und beenden.

Ein separater LD_PRELOAD-Test haengte ueber die bestehende API persistente Pools an und gab sie erst nach Synchronisierung und Kontextabbau frei. Getestet wurden unveraendertes OpenMP und ein isolierter nativer CPU-Graph-Executor. Letzterer kompiliert `ggml-cpu.c` und `ggml-cpu.cpp` ohne OpenMP; die uebrigen Bibliotheken bleiben unveraendert. Das ist kein vollstaendiger Build mit `GGML_OPENMP=OFF`.

Der native Executor bestand den bestehenden MOE-Test mit/ohne Read-ahead sowie `test-barrier 8 1`, einschliesslich wechselnder Workerzahlen und Graphen. Die Modell-Tokenfolgen stimmen mit der Referenz ueberein. Die kleinen TPS-Abstaende reichen angesichts der Streuung und der nur einmal gemessenen Pool-Varianten nicht fuer eine allgemeine Beschleunigungsbehauptung oder ein Deployment. Artefakte: `persistent-pools.cpp`, `native-build-commands.json`, `native-tests.json`, `variant-hashes.json`.

## CPU-Expertenphasen bei Nex

Eine separate instrumentierte Anfrage exportierte die bestehenden CPU-Phasenzaehler direkt vor dem Kontextabbau. Der normale angeforderte Stats-Export hatte beim Serverende keine Datei erzeugt; der zusaetzliche Test-Wrapper liest nur die vorhandenen Zaehler und aendert weder Pools noch Rechenpfad. Profil-TPS werden nicht als Vergleichswert verwendet.

Erfasst wurden 7760 Aufrufe, genau 194 pro Schicht, mit zusammen 1933.05 ms CPU-Kaltpfadzeit. Gate/Up beanspruchte 57.42%, Down 35.63%, Aktivierung 2.55% und die Differenz zur gemessenen Gesamtzeit 4.39%. Die Phasen enthalten ihre instrumentierungsbedingten Barrieren; die Zaehler sind kumulativ und enthalten auch Warmups. Daraus folgt keine exakte Zeit pro Nutzertoken.

Damit entfallen rund 93% dieser CPU-Zeit auf die beiden Matrixproduktphasen. Weitere reine Aktivierungs- oder Verwaltungsoptimierungen haben hier einen begrenzten Hebel. Ein aktueller Bandbreiten- oder Cache-Miss-Nachweis ist damit noch nicht erbracht; fuer Gate/Up/Down sind Gewichtszugriffe, bereits vorhandene Mehrzeilenpfade und sichere Ueberlappung die relevanteren Fragen. Daten: [nex-cpu-phases-summary.json](benchmark-results/perf-review-20261025/nex-cpu-phases-summary.json), `nex-cpu-phases.json`, `cpu-profile-export.cpp`.

## Neue Hotspots aus dem Qwen-Trace

Nsight 2022.4 lieferte CUDA-, Copy-, Runtime- und NVTX-Ereignisse. Der Profiler-Wrapper endete beim Aufraeumen mit Status 139; der separate Import gelang. Die SQLite-Datenbank ist konsistent, aber CUDA-Ereignisse enden rund 663 ms vor dem letzten Decode-NVTX-Bereich. Schritt 31 ist unvollstaendig, die letzten sechs Schritte fehlen. Diese Zeit wurde ausgeschlossen und nicht als GPU-Leerlauf gewertet.

Ausgewertet wurden die ersten 30 vollstaendig erfassten Draft-/Verify-Schritte der letzten Anfrage, einschliesslich der Zwischenraeume. Alle betrachteten Kernel wurden ueber ihre Launch-Korrelation zugeordnet; in diesem Fenster blieb ihre Ausfuehrung innerhalb der zugeordneten Host-Bereiche.

| Messgroesse | Wert |
| --- | ---: |
| Zusammenhaengendes Fenster | 2852.83 ms |
| GPU-Kernelzeit | 927.93 ms |
| GPU-Aktivitaet inklusive Transfers | 1037.41 ms, 36.36% |
| Zeit ohne GPU- oder CUDA-API-Aktivitaet | 1471.69 ms |
| Kernelstarts / Host-API-Zeit | 75225 / 435.34 ms |
| Stream-Synchronisationen / API-Zeit | 8574 / 234.85 ms |
| H2D / D2H | 584.53 MB / 47.48 MB |

API-Zeit und GPU-Arbeit ueberlappen und duerfen nicht addiert werden. Ohne CPU-Sampling ist nicht geklaert, wie viel der Luecken notwendige CPU-Berechnung, Scheduling oder vermeidbares Warten ist.

Die konkretesten noch offenen Kernelversuche sind:

1. **Q8_0-MMVQ mit fuenf Spalten:** 6250 Verify-Kernel mit zusammen 217.50 ms. SM75 nutzt hier zwei Warps und zwei Ausgabezeilen pro Block, 78 Register pro Thread. Die bestehenden Q8-Umgebungsvariablen greifen nur bei einer, zwei oder drei Spalten.
2. **Q6_K-MMVQ mit vier Spalten im Draft:** 30 Kernel mit zusammen 75.08 ms, rund 2.50 ms je Aufruf. Vier Warps, zwei Ausgabezeilen pro Block, 80 Register pro Thread. Die grosse Ausgabedimension passt zur Vokabularprojektion, der Trace beweist den Tensornamen jedoch nicht. Die vorhandenen Q6-Schalter greifen nur bei einer/drei Spalten.

Beide Pfade melden keine lokalen Register-Spills. Ein enger naechster Versuch waere, das bereits vorhandene Template `rows_per_block_override` fuer genau diese Typ-/Spaltenkombinationen auf SM75 mit einer und vier Zeilen zu messen. Warpzahl und Reduktionsreihenfolge sollten dabei unveraendert bleiben. Erst Operatorvergleich und reale Shapes, dann tokenkontrollierte Modellmessungen. Diese Varianten wurden in dieser Runde noch nicht implementiert oder gemessen; ein Speedup ist nicht nachgewiesen.

Die beiden Pfade machen zusammen etwa 31.5% der Kernelzeit des ausgewerteten Fensters aus, nicht 31.5% der Modelllaufzeit. Dispatchstellen: `ggml/src/ggml-cuda/mmvq.cu`, Faelle vier/fuenf Spalten um Zeile 1329/1337; Standardwerte in `calc_nwarps` und `calc_rows_per_block`. Einzelereignisse, Zeitfenster und Quellcode-Zuordnung: [trace-summary.json](benchmark-results/perf-review-20261025/qwen-nsys/trace-summary.json).

Graph-Neubauten bleiben messbar: Im unprofilierten Qwen-Kontrolllauf 76-80 Neubauten pro Anfrage bei 3.91-4.06 ms je Neubau. Das ergibt rund 305-325 ms beziehungsweise 2.72-2.84% der Decode-Zeit. Selbst vollstaendiges Entfernen dieser gemessenen Kosten waere hier nur ein kleiner einstelliger Prozenthebel; ein Graphcache muss zusaetzlich Scheduler-Allokationen, Eingaben und DFlash-Zustand korrekt erhalten. Beleg: [qwen-graph-cost.json](benchmark-results/perf-review-20261025/qwen-graph-cost.json).

Abschlusszustand: alle eigenen Benchmarkserver beendet, agollm weiterhin gestoppt, GPU wieder frei. Die letzte Kontrolle zeigte 1 MiB belegten GPU-Speicher und 0% Auslastung. Nur diese Dokumentation wurde als dauerhafte Aenderung aus der Runde behalten; die Versuche liegen separat im Ergebnisverzeichnis.

---

# Optimierungsrunde vom 2026-10-06

**Modellwechsel am 2026-10-07 optimiert:** agollm haelt den vorhandenen Leistungsmodus jetzt auch waehrend Entladen und Laden. Der kleine Router-Fix ist getestet und aktiv. 24 Wechselmessungen zeigen einen nutzbaren Vorteil, aber bei grossen Modellen weiterhin starken Dateicache-Einfluss. Messwerte und Grenzen stehen im letzten Abschnitt.

**Deployment am 2026-10-07 abgeschlossen:** Die geprueften CPU-/CUDA-Fixes sind jetzt auch im laufenden agollm-Worker aktiv. Fuenf Laufzeitdateien wurden aktualisiert, der Dienst neu gestartet und die geladenen Dateien gegen den getesteten Kandidaten verifiziert. Health-Checks und eine Testantwort ueber die agollm-API waren erfolgreich. Details, Belege und Backup stehen im Abschnitt zum Deployment nach agollm. Lookahead bleibt ausgeschlossen.

**Stand nach der Fortsetzung vom 2026-10-07:** Die offenen Messungen sind abgeschlossen. Weiterhin kein belastbarer Gewinn von 3-5 Modell-TPS. Der warme Kolibri-Vergleich zeigt nur +0.4 bis +0.6 TPS im Median bei ueberlappenden Einzelwerten, Nex praktisch Gleichstand, Qwen mit festen Draft-Caps und identischen Anfragepaaren +0.04 TPS. Top-K hat messbare, aber Shape-abhaengige Mikrogewinne und kleine 512-Experten-Decode-Regressionen. Details und Grenzen stehen im Abschnitt zur Fortsetzung unten. `agollm` laeuft wieder.

Ziel: weitere 3-5 Tokens/s bei den groesseren vorhandenen Modellen durch Codeaenderungen, bessere Inferenzpfade und Kerneloptimierungen. Die bereits optimierten Einstellungen aus `../agollm` waren die Referenz. Nach der Praezisierung des Auftrags wurden keine weiteren Parametersuchen verfolgt.

**Ergebnis: Ein belastbarer Gewinn von 3-5 Tokens/s wurde nicht erreicht.** Kleine Codeverbesserungen und Korrekturen sind im Arbeitsbaum erhalten. Das groessere CPU/GPU-Ueberlappungsexperiment bleibt separat, weil der Nutzen nicht ausreichend belegt ist. Die Runde wurde auf Wunsch des Benutzers beendet; es laufen keine eigenen Benchmarkprozesse mehr. `agollm` wurde wieder gestartet und meldete seine Worker bereit.

## Messgrundlage und Grenzen

- Hardware: Ryzen 7 4800H, 8 Kerne/16 Threads, rund 30 GiB nutzbarer RAM; GTX 1660 Ti Mobile, SM75, 6 GiB VRAM.
- Referenz: bestehender optimierter Release-Build `build-main-sm75/bin`, Git-Ausgangspunkt `9ca564aab`. Dieser Build wurde nicht ueberschrieben.
- Kandidaten: separate Bibliotheken aus den geaenderten Uebersetzungseinheiten, mit den Compile- und Linkoptionen des Referenz-Builds. Andere Objekte wurden wiederverwendet. Kein vollstaendiger Neubau aller Plattformen.
- Modellstart mit den jeweiligen agollm-Rezepten. Zusaetzliche Flags nur fuer ausdruecklich bezeichnete Codeexperimente; waehrend der Messrunden keine dauerhaften Aenderungen an agollm-Konfiguration oder produktiven Binaries. Das anschliessende Deployment ist unten separat dokumentiert.
- Messanfragen: greedy, Temperatur 0, Top-k 1, Seed 42, `ignore_eos=true`. Drei Messlaeufe nach Warmup. Die Tabelle nennt Decode-Tokens/s aus den Server-Timings, nicht den Gesamtdurchsatz einschliesslich Promptverarbeitung.
- Qwen und Nex: derselbe lokale Code-Prompt, 498 Prompt-Tokens, jeweils 512 generierte Tokens. Warmup: Qwen 256, Nex 512 Tokens. Kolibri: Prosa-Prompt mit der Chatvorlage seines Profils, 211 Prompt-Tokens, 256 generierte Tokens und 256 Warmup-Tokens.
- Token-IDs und deren Hashes sowie physische Prozess-I/O wurden gespeichert. Drei aufeinanderfolgende Laeufe ersetzen keinen wiederholten Vergleich in wechselnder Reihenfolge mit kontrollierten Temperaturen, Takten und Dateicache-Zustaenden.
- Bei Qwen waehlt DFlash seine Draft-Laenge zeitabhaengig. Unterschiedliche adaptive Entscheidungen gingen teilweise mit unterschiedlichen Tokenfolgen einher. Solche Vergleiche isolieren den Effekt einer Codeaenderung nicht sauber.

Die Rohdaten liegen unter `benchmark-results/perf-review-20261006/`. Dieser Verzeichnisbaum ist ignoriert und lokal; er wird durch einen Commit von `optimize.md` nicht automatisch mit versioniert.

## Durchsatz der abgeschlossenen Modelllaeufe

| Modell / Rezept | Codevariante / Laufname | Median TPS | Einzelwerte TPS | Bewertung |
| --- | --- | ---: | --- | --- |
| Qwen3.6-35B-A3B hybrid | Referenz, `qwen-code-control` | 48.00 | 45.94 / 48.00 / 49.30 | Ausgangspunkt |
| Qwen | CPU-Pfad + Top-K, `qwen-cpu-topk` | 48.49 | 47.81 / 48.55 / 48.49 | +0.49; korrespondierende Tokenfolgen identisch, kleiner Effekt nicht abgesichert |
| Qwen | Zusaetzliche ADD-Fusion + CPU-Endbarriere, `qwen-kernel-all` | 47.81 | 47.81 / 47.35 / 48.46 | Kein Vorteil; korrespondierende Tokenfolgen identisch |
| Qwen | CPU + Top-K + CUDA-Typcache, `qwen-code-final` | 47.81 | 47.81 / 43.81 / 49.30 | Kein belegter Gewinn; adaptive Draft-Pfade und Tokenfolgen abweichend |
| Qwen | Experimentelle Ueberlappung, `qwen-lookahead-fixed` | 50.24 | 50.13 / 50.24 / 50.83 | Beobachtete +2.24; nur erster Lauf mit identischer Tokenfolge, nicht als gesicherter Gewinn uebernommen |
| Nex N2.5 Mini i1 | Referenz, `nex-i1-code-control` | 35.72 | 35.78 / 35.72 / 35.12 | Ohne spekulatives Decoding |
| Nex | Code inkl. CPU-Quellsynchronisierung, `nex-i1-code-final` | 35.26 | 35.45 / 35.26 / 34.98 | -0.46; alle Tokenfolgen identisch, kein Geschwindigkeitsnachweis |
| Nex | Experimentelle Ueberlappung, `nex-i1-lookahead` | 35.89 | 35.89 / 36.71 / 35.58 | +0.17 gegen Referenz; alle Tokenfolgen identisch, praktisch kein nachgewiesener Nutzen |
| Kolibri-1, grosses Q4_K_M-Modell | Referenz mit Chatvorlage, `kolibri-chat-control` | 26.61 | 19.50 / 26.61 / 27.68 | Dateicache waermt sich noch stark auf |
| Kolibri-1 | Abschliessender Codestand, `kolibri-chat-final` | 27.19 | 26.14 / 27.22 / 27.19 | Identische Tokenfolgen; +0.58 im Median nicht dem Code zurechenbar |

Wichtig zur Versionszuordnung: `qwen-code-final` entstand vor der spaeteren CPU-Quellsynchronisierung im CUDA-Kopierpfad. Der Nex-Kandidat enthaelt diese Korrektur bereits. Beide entstanden vor der abschliessenden atomaren Initialisierung der Read-ahead-Seitengroesse. Nur `kolibri-chat-final` nutzt den kompletten abschliessenden Bibliotheksstand. Die Bezeichnung `final` in aelteren Laufnamen bedeutet deshalb nicht, dass alle spaeteren Aenderungen enthalten sind.

Kolibri ist besonders durch Speicherresidenz beeinflusst: Die Referenz las in den drei Messanfragen zusammen 5.83 GB physisch, der Kandidat nur 0.234 GB. Bereits der letzte Referenzlauf erreichte 27.68 TPS bei fast keinem physischen Nachladen. Der geplante Rueckvergleich `kolibri-chat-control-warm` wurde beim Beenden der Runde vor dem ersten gespeicherten Messlauf gestoppt. Damit fehlt die warme Gegenprobe. Ein frueherer Lauf ohne Chatvorlage, `kolibri-code-control`, brach wegen Wiederholungen schon nach 26 Tokens ab und ist kein brauchbarer Durchsatzvergleich.

Maschinenlesbare Auswertung: [final-code-results.json](benchmark-results/perf-review-20261006/final-code-results.json) und [final-code-results.csv](benchmark-results/perf-review-20261006/final-code-results.csv). Fuer den abgebrochenen Rueckvergleich gilt zusaetzlich dessen [aborted.json](benchmark-results/perf-review-20261006/kolibri-chat-control-warm/aborted.json).

## Erhaltene Codeaenderungen und Erfolge

### CPU-MoE-Pfad

Datei: [ggml/src/ggml-cpu/ggml-cpu.c](ggml/src/ggml-cpu/ggml-cpu.c).

1. Die Aktivierungsquantisierung in `ggml_compute_forward_moe_cold` verteilt Tokenzeilen jetzt mit `t += nth`. Zuvor startete jeder Thread bei `ith`, lief aber mit `t++` weiter. Bei mehreren Tokens wurden dieselben Zeilen mehrfach und nebenlaeufig beschrieben. Die neue Aufteilung vermeidet redundante Arbeit und diese ueberlappenden Schreibzugriffe; die notwendige Produzentenbarriere bleibt erhalten.
2. Die zusaetzliche Barriere nach dem Experten-Read-ahead wird in `MUL_MAT_ID`, `MUL_MAT_ID_COLD` und `MOE_COLD` nur ausgefuehrt, wenn Read-ahead aktiv ist. Bei deaktiviertem Read-ahead entfielen bisher zwar die Seitenzugriffe, nicht aber die zweite Barriere.
3. Die gecachte Read-ahead-Aktivierung und die lazy initialisierte Seitengroesse verwenden atomare Werte. Das beseitigt weitere Datenrennen bei der Initialisierung. Die Konfiguration wird weiterhin als prozessweit konstant behandelt.

Das ist eine kleine, nachvollziehbare Verbesserung des vorhandenen Pfads. Ein modellweiter Gewinn von mehreren TPS ist dadurch nicht belegt; Kolibri aktiviert Read-ahead und spart dort folglich die zusaetzliche Barriere nicht.

### CUDA-Top-K fuer MoE-Routing

Datei: [ggml/src/ggml-cuda/topk-moe.cu](ggml/src/ggml-cuda/topk-moe.cu).

Drei dynamisch indizierte Schreibzugriffe auf lokale Thread-Arrays wurden durch entrollte Schleifen mit konstanten Array-Indizes ersetzt. Das erlaubt dem Compiler, diese Werte in Registern zu halten und lokale Speicherzugriffe zu vermeiden. Auswahlreihenfolge, Gleichstandsbehandlung und Gleitkommaoperationen bleiben erhalten.

Die ersten isolierten Messungen zeigten beispielsweise bei 128 Experten und einer Zeile etwa 4.2 auf 3.0 Mikrosekunden sowie bei 512 Experten und 512 Zeilen etwa 25.5 auf 12.1 Mikrosekunden. Bei 512 Experten im Decode war der Effekt dagegen gering oder leicht negativ. Diese Mikrobenchmarks sind vorlaeufig: Eine zweite Serie mit einer Sekunde GPU-Warmup je Fall und umgekehrter Reihenfolge wurde vorbereitet, wegen des Rundenendes aber nicht mehr ausgefuehrt. Deshalb werden diese Zahlen nicht als abgesicherter Kernel-Speedup oder als Modell-TPS-Gewinn gewertet.

### CUDA-Metadaten und sichere Host-Kopien

Datei: [ggml/src/ggml-cuda/ggml-cuda.cu](ggml/src/ggml-cuda/ggml-cuda.cu).

- Der unveraenderliche Geraetetyp wird bei der Registrierung aus `cudaDeviceProp.integrated` gespeichert. Wiederholtes `ggml_backend_dev_type()` fragt nicht mehr jedes Mal den Treiber ab. Isoliert sanken 1000 Aufrufe von rund 1.77 Sekunden auf rund 10 Mikrosekunden. Die grosse Wirkung trat im experimentellen Scheduler auf, der diesen Getter pro Knoten aufrief; sie darf nicht auf den normalen Tokenpfad hochgerechnet werden. Das intern teilweise absichtlich ueberschriebene `info.integrated` wird nicht als Ersatz verwendet.
- Vor einer asynchronen Kopie aus einem gepinnten CPU-Puffer wird der Quell-Backend synchronisiert. Ein asynchron berechneter CPU-Tensor, einschliesslich Views darauf, muss fertig sein, bevor CUDA ihn liest. Die Kopie und ihre GPU-Verbraucher bleiben im Zielstream geordnet. Diese Aenderung ist eine Korrektheitsreparatur und kein behaupteter Geschwindigkeitsgewinn.

### Pruefung der Korrektheit

- Top-K: 10,976 direkte Vergleichsfaelle je Bibliothek; Gewichtsbits und geordnete Experten-IDs stimmen zwischen Referenz und Kandidat exakt ueberein. Abgedeckt sind verschiedene Expertenzahlen, Tokenzahlen, Auswahlgroessen, Bias/Normalisierung/Gating, Gleichstaende und teilweise NaN-Eingaben.
- Bestehender CUDA-Backendtest fuer `TOPK_MOE`: 320/320 Faelle bestanden.
- [tests/test-moe-multi-row.cpp](tests/test-moe-multi-row.cpp) prueft jetzt auch vollstaendige `MOE_COLD`-Graphen: 1/3/9 Tokens, kalte/gemischte/heisse Expertenmasken, Optimierungspfade an/aus sowie 1/2/4/8 Threads. 72 Graphberechnungen je Read-ahead-Modus, beide Modi bestanden. `GGML_ASSERT` stellt sicher, dass die Pruefungen auch im Release-Build aktiv bleiben.
- CPU-zu-CUDA-Kopierpfad: insgesamt 192 Graphfaelle ueber direkte Tensoren und CPU-Views, mit 192 tatsaechlichen asynchronen CPU-Jobs je Layout; Ausgaben identisch, maximaler Fehler 0. Getestet mit dem urspruenglichen Scheduler, damit dessen experimentelle Schutzmassnahmen die Korrektur nicht verdecken.
- Gecachter CUDA-Typ gegen rohe Treibereigenschaft mit einem und zwei virtuellen Geraeten geprueft.
- Geaenderte Uebersetzungseinheiten und Test gebaut, abschliessender Diff erneut gelesen, `git diff --check` bestanden.

Grenzen: Kein Nachweis auf HIP oder auf Hardware ohne AVX2. Numerisch identische Resultate sind allein kein Race-Detector; insbesondere gleichwertige ueberlappende Schreibzugriffe koennen dabei unentdeckt bleiben. Die Korrektur der Quantisierungsschleife ist durch die eindeutige Aufteilung der Zeilen begruendet.

## Nicht uebernommene Versuche und Misserfolge

| Versuch | Befund | Entscheidung |
| --- | --- | --- |
| CPU/GPU-Lookahead fuer kalte Experten | Zusaetzlicher GPU-Praefix wurde vor der kalten CPU-FFN gestartet. Nach Fehlerbehebung bei Qwen beobachtete +2.24 TPS, aber adaptive DFlash-Pfade abweichend; bei Nex nur +0.17 TPS. | Separater Patch, nicht im Produktcode. |
| Erste Lookahead-Fassung | Wiederholte CUDA-Geraeteeigenschaftsabfragen im Knotendurchlauf vergroesserten den Graphaufbau von Millisekunden auf etwa 2.5 Sekunden. | Diagnosepfad korrigiert, langsame/abgebrochene Laeufe nicht als Leistungsnachweis verwendet. Kein Beleg, dass allein der CPU-Koordinator die Ursache war. |
| Fusion der Addition heisser/kalter Experten mit gewichteter MoE-Reduktion | 588 Vergleichsfaelle bestanden, davon 112 tatsaechlich fusionierte Faelle. Der gemeinsame Qwen-Versuch mit CPU-Endbarriere war nicht schneller. | Als Experiment erhalten, kein belegter isolierter Nutzen. |
| Weglassen einer CPU-Endbarriere bei abschliessenden reinen View-Knoten | Numerische Vergleiche bestanden; im Modellversuch zusammen mit der ADD-Fusion kein Gewinn. | Nicht uebernommen. |
| Geteilte Aktivierungsquantisierung fuer weitere Gate/Up-Pfade | Routing-Gate/Up teilt Quantisierung bereits; Down erhaelt andere Eingaben. Bei dichten Shared-Expert-Pfaden fuer kleine Mehrtoken-Batches blieb etwas doppelte Arbeit. | Nur analysiert: im ausgewaehlten Trace 770 doppelte Aufrufe mit zusammen etwa 1.84 ms GPU-Zeit in 2.1 s, zu klein als alleiniger Hebel fuer 3-5 TPS. |
| Kolibri ohne Chatvorlage | Wiederholungsschutz beendet nach 26 Tokens. | Ausgeschlossen; mit Profil-Chatvorlage wiederholt. |
| Warmer Kolibri-Rueckvergleich und strengere Top-K-Mikromessung | Bei Rundenende noch nicht abgeschlossen bzw. nicht ausgefuehrt. | Offen dokumentiert, keine Ergebnisse erfunden. |

Die experimentelle Ueberlappung erforderte zusaetzliche Abhaengigkeitsregeln fuer CPU-Ergebnisse und Views. Synthetische Gleichheits- und Fallbacktests bestanden, rechtfertigen aber ohne klaren Modellgewinn keine dauerhafte Vergroesserung des Schedulers.

## Verbleibendes Optimierungspotenzial

Die folgenden Punkte sind Hypothesen fuer eine weitere Runde, keine zugesagten Gewinne. Bei etwa 48 TPS erfordern weitere 3-5 TPS ungefaehr 1.2-2.0 ms weniger Zeit pro generiertem Token. Einige eingesparte Mikrosekunden im Routing reichen dafuer alleine nicht.

1. **Kritischen CPU/GPU-Pfad und Graphstartkosten genauer aufloesen.** Der lokale Nsight-Trace zeigte in einem ausgewaehlten Decode-Fenster GPU-Aktivitaet von ungefaehr einem Drittel der Zeit und viele kleine Kernel. Das deutet auf Luecken zwischen GPU-Arbeiten hin, beweist aber keine vermeidbare CPU-Ursache: CPU-Sampling und eine vollstaendige Zuordnung der Wartezeiten fehlen. Naechster sinnvoller Schritt waere, CPU-FFN, Host-Starts, Transfers und Stream-Abhaengigkeiten entlang desselben Tokens zu messen. Danach gezielt vorhandene Graphen wiederverwenden oder zusammenhaengende kleine Operationen fusionieren. Die reine Vorverlagerung eines GPU-Praefixes war bislang nicht ausreichend.
2. **Kalte CPU-FFN bei kleinen Verifikationsbatches.** Pruefen, ob Gate/Up/Down weiterhin dieselben Gewichtsbereiche mehrfach laden oder ob Arbeitspakete und Barrieren zu klein sind. Ansatzpunkte sind gemeinsame Bearbeitung mehrerer Zeilen, Cache-Tiling und Weiterverwendung quantisierter Aktivierungen. Der Fork hat davon bereits mehrere Varianten; sie zuerst profilieren, statt dieselbe Optimierung erneut einzubauen. Quantisierung und numerische Eigenschaften muessen erhalten bleiben.
3. **Bei Kolibri Speicherresidenz als eigene Codefrage behandeln.** Das grosse GGUF liegt ueber dem RAM-Budget. Experten-Read-ahead, Auswahl der vorausgeladenen Slabs und Speicher-Lebenszeiten koennen wichtiger sein als einzelne CUDA-Kernel. Ein neuer Versuch muss kalte und warme Zustaende getrennt auswerten und physische Reads erfassen. Die jetzigen Messungen belegen den Einfluss des Nachladens, noch keine bessere Prefetch-Strategie.
4. **DFlash-Adaptivitaet fuer Codevergleiche nachvollziehbar machen.** Die vorhandenen Entscheidungen samt Tokenfolgen reproduzieren bzw. kontrolliert wiedergeben, um Scheduler-Gewinne von einer geaenderten Draft-Laenge zu trennen. Die beobachteten Tokenabweichungen trotz greedy Anfrage separat auf erwartetes Verhalten und moegliche Korrektheitsprobleme untersuchen. Das ist zuerst eine Mess- und Korrektheitsaufgabe, keine Aufforderung zur erneuten Abstimmung der Produktionsparameter.
5. **Top-K-Mikrobenchmark abschliessen und nach realen Shapes gewichten.** Warmup und umgekehrte Reihenfolge sind vorbereitet. Falls die relevanten 512-Experten-Decode-Shapes dauerhaft langsamer werden, die Registervariante dort begrenzen oder zuruecknehmen. Positive Prefill-Zahlen allein rechtfertigen keine pauschale Beschleunigungsbehauptung.

Niedrige Prioritaet: weitere einzelne Mikrosekunden-Fusionen ohne Anteil am kritischen Pfad, ein grosser neuer Scheduler ohne vorherigen Nachweis und erneute allgemeine Parameter-Sweeps.

## Arbeitsstand nach der ersten Runde und Wiederaufnahme

- Die vier oben genannten Quelldateien/Testdateien enthalten die erhaltenen Aenderungen. Bis zum Abschluss der ersten Runde wurde kein Commit, Push, PR oder Deployment erstellt.
- Bereits vorher vorhandene Aenderungen an `start-lythri-4b.sh` und den Templates `lythri-4b.jinja` / `mimo-v2.6-distill.jinja` wurden erhalten.
- Der komplette letzte Bibliotheksstand der ersten Runde liegt lokal in `benchmark-results/perf-review-20261006/final-complete-bin/`; CPU aus `cpu-final-bin`, CUDA aus `cuda-host-sync/bin`. Das ist ein isoliertes Testruntime-Verzeichnis mit Symlinks auf weitere Referenzbibliotheken, kein eigenstaendiges Distributionspaket. Zum damaligen Zeitpunkt nutzte `agollm` weiterhin seinen bisherigen Build.
- Build-/Testbelege: `cpu-final-build.json`, `cuda-host-sync/`, `cuda-source-sync-validation.json`, `cuda-device-type/validation.json`, `topk-registers/backend-ops.log`, `product-code-review.json`.
- Nicht uebernommene Patches: `cpu-cold-lookahead.patch`, `cpu-tail.patch`, `cpu-async-views.patch` sowie die Artefakte in `combine-add/`.
- Profiling: `qwen-profile-fixed/trace-summary.json` und zugehoerige Trace-Dateien. Profiling-Laeufe sind keine Durchsatzreferenzen.
- Reproduzierbarer Modellrunner: `run_recipe.py`; pro Lauf sind Rezept, Startkommando, Metadaten, Anfragen, Timings und Token-Hashes gespeichert. Neuere Laeufe enthalten ausserdem `loaded-libraries.json` zur Kontrolle der tatsaechlich geladenen Bibliotheken.
- Noch offene Pruefungen: warmer Kolibri-Rueckvergleich, umgekehrter Top-K-Mikrovergleich mit Warmup, streng kontrollierter Vergleich des gesamten letzten Codestands bei Qwen/Nex. Sie wurden nach dem Wunsch, die Runde zu beenden, nicht weiter ausgefuehrt.

## Fortsetzung am 2026-10-07

Auf Wunsch des Benutzers wurden die offenen Tests wieder aufgenommen. Die obigen Angaben beschreiben den Abschluss der ersten Runde. Diese Fortsetzung ist ebenfalls abgeschlossen: vier Top-K-Serien mit je 24 Shapes sowie elf Modellprozesse mit insgesamt 33 vollstaendigen Messanfragen und separaten Warmups. `agollm` wurde nach den Tests wieder gestartet. In dieser Fortsetzung wurden weder Produktquellen noch agollm-Rezepte oder produktive Binaries geaendert.

### Referenz neu abgesichert

`build-main-sm75` war zwischen den Runden neu gebaut worden und enthielt nicht mehr die urspruenglichen Referenzbibliotheken. Deshalb wurden neue A/B-Bibliotheken erstellt: Referenzquellen aus dem unveraenderten HEAD `9ca564aab`, Kandidatenquellen aus dem unveraenderten Arbeitsbaum. Compileoptionen und alle uebrigen Linkobjekte sind je Vergleich identisch. Gemeinsame Server-/Llama-/GGML-Bibliotheken wurden kopiert und fuer die Runde festgehalten. Die Laufzeitaufloesung faellt nicht auf `build-main-sm75` zurueck.

Die drei agollm-Rezepte, ihre expandierten Argumente/Umgebungen und die relevanten Spawn-Quelldateien sind gegenueber der ersten Runde unveraendert. Der Runner erfasst jetzt vor/nach jeder Anfrage CPU-/GPU-Temperatur und GPU-Takte sowie weiterhin physische Lesezugriffe. Das sind Momentaufnahmen, keine kontinuierliche Takt- oder Temperaturkontrolle.

Belege: [ab-runtime-manifest.json](benchmark-results/perf-review-20261007/ab-runtime-manifest.json), [recipe-and-runner-audit.json](benchmark-results/perf-review-20261007/recipe-and-runner-audit.json), [dependency-resolution.json](benchmark-results/perf-review-20261007/dependency-resolution.json).

### Warmer Top-K-Mikrovergleich abgeschlossen

Vier Serien in der Reihenfolge Kandidat, Referenz, Referenz, Kandidat; jeweils eine Sekunde GPU-Warmup pro Fall. Alle 24 getesteten Shapes zeigen in beiden Paarvergleichen dieselbe Richtung. Die maximalen Abweichungen zwischen Wiederholungen lagen bei etwa 0.73% fuer die Referenz und 1.64% fuer den Kandidaten.

| Experten / Batch | Aenderung der Kernelzeit | Einordnung |
| --- | ---: | --- |
| 128 Experten, kleine Decode-/Verify-Batches | -7.06% bis -8.23% | Wiederholbarer Mikrogewinn |
| 256 Experten, kleine Decode-/Verify-Batches | -3.38% bis -5.25% | Wiederholbarer Mikrogewinn |
| 512 Experten, Batch 1 ohne/mit Bias | +3.09% / +3.97% | Kleine Regression |
| 512 Experten, Batch 3/5 mit Bias | +3.04% / +2.57% | Kleine Regression |
| 512 Experten, Batch 3/5 ohne Bias | +0.45% / -1.22% | Geringer Effekt |
| 512 Experten, Batch 512 ohne Bias | -51.48%, 25.7545 auf 12.4973 us | Deutlicher Prefill-Mikrogewinn |
| 512 Experten, Batch 512 mit Bias | -37.21%, 23.8298 auf 14.9628 us | Deutlicher Prefill-Mikrogewinn |

Die fruehen Mikrobenchmarkzahlen der ersten Runde werden damit genauer eingeordnet: Die Verbesserung ist nicht fuer alle Shapes gegeben. Bei 512 Experten steigt die Registerzahl ohne/mit Bias von 48/49 auf 63/90, waehrend der lokale Stack von 128 auf 0 Bytes faellt. Eine getrennte Auswahl der Kernelvariante nach Shape/Bias bleibt eine ungetestete Moeglichkeit. In dieser Fortsetzung wurde der Produktcode nicht geaendert. Vor der letzten Kandidatenserie meldete ein GPU-Snapshot kurz `SW Thermal Slowdown`; die uebrigen Snapshots nicht. Auch deshalb keine Uebertragung der Prozentwerte auf Modell-TPS.

Belege: [Top-K-Ergebnisse](benchmark-results/perf-review-20261007/topk-warm/results.json), [alle Shape-Vergleiche](benchmark-results/perf-review-20261007/topk-warm/shape-diffs.csv).

### Warmer Kolibri-Vergleich abgeschlossen

Drei Prozesse in der Reihenfolge Referenz A, Kandidat, Referenz B. Je Prozess drei vollstaendige Warmup-Anfragen und drei Messanfragen mit jeweils 256 Tokens und identischem formatiertem Prompt.

| Variante | Median TPS | Einzelwerte TPS | Physische Reads der drei Messanfragen |
| --- | ---: | --- | ---: |
| Referenz A | 27.1132 | 26.9610 / 27.4470 / 27.1132 | 667648 Bytes |
| Kandidat | 27.7163 | 27.7163 / 27.7861 / 26.9602 | 0 Bytes |
| Referenz B | 27.3146 | 26.0340 / 27.3146 / 27.4885 | 0 Bytes |

Alle neun Messanfragen haben identische Token-IDs; alle angeforderten Tokens wurden erzeugt. Der Kandidat liegt im Median 0.6031 TPS ueber Referenz A und 0.4017 TPS ueber Referenz B. Die Spannen der Einzelmessungen ueberlappen. Der grosse SSD-Effekt ist aus den Messanfragen weitgehend entfernt, aber ein belastbarer Gewinn von 3-5 TPS liegt weiterhin nicht vor. CPU-Temperatursnapshots lagen je nach Prozess etwa zwischen 91.6 und 95.0 Grad Celsius; eine vollstaendig kontrollierte thermische Messumgebung war das nicht.

Aktuelle Modell-Rohdaten und Auswertung: [round-results.json](benchmark-results/perf-review-20261007/round-results.json), [round-results.csv](benchmark-results/perf-review-20261007/round-results.csv), erzeugt mit `benchmark-results/perf-review-20261007/summarize_round.py`.

### Nex-Vergleich abgeschlossen

Referenz A, Kandidat, Referenz B; je Prozess zwei Warmup-Anfragen und drei Messanfragen zu jeweils 512 Tokens. Keine Aenderung am agollm-Rezept und kein spekulatives Decoding.

| Variante | Median TPS | Einzelwerte TPS | Physische Reads der drei Messanfragen |
| --- | ---: | --- | ---: |
| Referenz A | 35.1677 | 35.4703 / 35.1115 / 35.1677 | 458752 Bytes |
| Kandidat | 35.1473 | 35.1439 / 35.5629 / 35.1473 | 0 Bytes |
| Referenz B | 35.1047 | 34.2803 / 35.1047 / 35.4134 | 0 Bytes |

Alle neun Messanfragen erzeugen dieselben 512 Token-IDs. Der Kandidat liegt zwischen den Referenzmedianen, mit -0.0204 bzw. +0.0426 TPS Unterschied. Das ist praktisch Gleichstand. Die groessere negative Differenz der ersten Runde wiederholt sich damit nicht; ein Leistungsgewinn ergibt sich ebenfalls nicht.

### Qwen-Abweichungen genauer eingegrenzt

Der neue Vergleich mit unveraendertem Profil ergibt 46.4366 TPS fuer die Referenz (46.7183 / 43.1955 / 46.4366) und 47.8159 TPS fuer den Kandidaten (47.8159 / 43.2197 / 49.2245). Die ersten beiden Anfragepaare sind jeweils tokenidentisch und haben identische adaptive Cap-Folgen; ihre Differenzen betragen +1.0976 und +0.0241 TPS. Das dritte Paar unterscheidet sich in der Cap-Folge und ab Tokenindex 507. Der Medianunterschied von +1.3792 TPS ist deshalb kein sauber isolierter Codegewinn. Die Referenz las insgesamt etwa 14.1 MB physisch, der Kandidat 0 Bytes.

Bereits die unveraenderte Referenz der ersten Runde erzeugt zwischen Wiederholungen unterschiedliche Tokenfolgen, teilweise ab Tokenindex 41. Die adaptive Cap-Auswahl wird zwar pro Anfrage zurueckgesetzt, ihre erste zeitabhaengige Bestwahl erfolgt aber fruehestens nach 65 decodierten Tokens. Fruehere Abweichungen koennen daher nicht pauschal dieser Entscheidung in derselben Anfrage zugeschrieben werden.

`LLAMA_EXPERT_WARM_RESET=request` leert die geladenen Warm-Experten nicht, sondern setzt unter anderem Alters-/Admission-Historie zurueck. Zudem bleibt ein asynchroner Admission-Cursor erhalten. Vorherige Anfragen koennen damit beeinflussen, welche Experten ueber CPU oder GPU berechnet werden. Das ist eine weitere plausible Einflussgroesse, beweist weder numerische Harmlosigkeit noch einen Acceptance-/Rollback-Fehler. Der folgende Diagnosevergleich mit `LLAMA_DFLASH_ADAPTIVE=0` und dem unveraenderten Profil-Maximum von vier Draft-Tokens wird getrennt vom normalen Profilvergleich ausgewertet.

Quellstellen, Tokenindizes und Diagnosegrenzen: [dflash-analysis.json](benchmark-results/perf-review-20261007/dflash-analysis.json).

### Qwen mit fester Draft-Obergrenze und erneutes Lookahead-Experiment

Je Variante ein frischer Serverprozess mit zwei Warmup-Anfragen und drei Messanfragen, jeweils 512 Tokens. Die zeitabhaengige Cap-Auswahl wurde nur fuer die Testprozesse abgeschaltet. Das Experiment aktiviert zusaetzlich `LLAMA_EXPERT_CPU_ASYNC=1` und `GGML_SCHED_MOE_COLD_SPLIT=2`. Das ist eine Diagnose unter kontrollierter Obergrenze, kein geaendertes oder neu abgestimmtes Produktionsprofil.

| Variante | Median TPS | Einzelwerte TPS | Ausgaben gegen Referenz |
| --- | ---: | --- | --- |
| Referenz | 48.4550 | 48.4550 / 48.9203 / 48.2350 | Referenzfolge |
| Regulaerer Kandidat | 48.4911 | 47.4166 / 49.4050 / 48.4911 | Alle positionsgleichen Warmup-/Messanfragen exakt identisch |
| Lookahead-Experiment | 49.5745 | 49.5745 / 51.0818 / 48.8467 | Alle drei Messanfragen abweichend |

Alle Messanfragen lesen 0 Bytes physisch. Referenz und regulaerer Kandidat stimmen in allen fuenf positionsgleichen Anfragen inklusive der Warmups bei saemtlichen 512 Token-IDs und den Draft-Zaehlern ueberein. Innerhalb eines Prozesses unterscheiden sich die Ausgaben weiterhin zwischen Anfragepositionen. Die Differenz der Variantenmediane betraegt fuer den regulaeren Kandidaten nur +0.0361 TPS. Die einzelnen paarweisen Differenzen wechseln das Vorzeichen (-1.0384 / +0.4847 / +0.2562 TPS); deren Median ist +0.2562 TPS.

Lookahead liegt rechnerisch +1.1195 TPS ueber der Referenz und +1.0833 TPS ueber dem regulaeren Kandidaten, erzeugt aber andere Tokenfolgen: Erste Abweichungen der Messanfragen an den nullbasierten Tokenindizes 41, 299 und 37. Bereits die Warmups unterscheiden sich. Diese Differenzen bestehen trotz ausgeschalteter Adaptivitaet. Damit ist die Erklaerung allein durch zeitabhaengige Cap-Auswahl fuer dieses Experiment widerlegt. Eine Korrektheitsregression oder andere numerische/Backend-Effekte sind nicht ausgeschlossen; es liegt kein sauberer Speedup-Nachweis bei gleichem Arbeitsvolumen vor. Das Experiment bleibt ausserhalb des Produktcodes.

Die rein lesende Nachanalyse nennt geaenderte Cold-/Hot-Graphreihenfolge, Splitgrenzen, Speicherlebenszeiten und Warm-Expert-Publish-Zeitpunkte als moegliche Einfluesse. CUDA-Fusion haengt unter anderem von Graphgrenzen und konkreten Speicherueberlappungen ab. Es wurde aber weder der Verlust einer bestimmten Fusion noch eine konkrete Race als Ursache nachgewiesen. Details und Quellstellen: [lookahead-fixed4-analysis.json](benchmark-results/perf-review-20261007/lookahead-fixed4-analysis.json).

Beide experimentellen Uebersetzungseinheiten wurden fuer diese Diagnose frisch aus HEAD plus dokumentiertem Patch mit den aktuellen Flags gebaut. Es wurden keine historischen Experimentobjekte fuer den endgueltigen Link uebernommen. Reproduktion und Hashbelege: [lookahead-build.json](benchmark-results/perf-review-20261007/lookahead-build.json), [lookahead-dependencies.json](benchmark-results/perf-review-20261007/lookahead-dependencies.json), `benchmark-results/perf-review-20261007/build_lookahead.py --fresh-objects --build`.

### Prioritaeten nach dieser Fortsetzung

1. Vor weiteren Lookahead-Leistungsversprechen die erste Logit-/Routing-Abweichung mit reproduzierbarem Expertenzustand und gleicher Anfragehistorie isolieren. Synthetische Kopier-/Abhaengigkeitstests genuegen nicht, um die beobachteten Modellabweichungen zu erklaeren.
2. Falls Top-K weiter bearbeitet wird, gezielt die 512-Experten-Decode-Regression adressieren, ohne den nachgewiesenen Prefill-Vorteil zu verlieren. Eine Shape-/Bias-Auswahl wurde noch nicht implementiert oder getestet.
3. Fuer mehrere zusaetzliche Modell-TPS bleibt der kritische CPU-FFN-/Transfer-/Graphstart-Pfad entscheidend. Die jetzt besser kontrollierten Gesamtmessungen rechtfertigen weder eine allgemeine +3-5-TPS-Behauptung noch die Uebernahme eines groesseren Schedulers allein aufgrund der Mikrobenchmarks.

Alle in der ersten Runde konkret offen gebliebenen Vergleiche wurden damit nachgeholt. Weiterfuehrende Logit-/Routing-Diagnostik und neue Kernelvarianten sind moegliche neue Experimente, keine noch laufenden Tests dieser Runde.

## Deployment nach agollm am 2026-10-07

Auf Wunsch des Benutzers wurden die noch fehlende Uebernahme der getesteten Laufzeitdateien und der anschliessende Neustart umgesetzt. Quelle ist der regulaere Kandidat aus `benchmark-results/perf-review-20261007/candidate-bin`, dessen Modell- und Korrektheitstests oben dokumentiert sind. Die experimentelle Lookahead-Variante wurde nicht uebernommen.

Aktualisiert wurden unter `/home/andi/src/agollm/workers/llama/` die fuenf Dateien `llama-server`, `libggml-cpu.so.0`, `libggml-cuda.so.0`, `libggml-base.so.0` und `libllama-common.so.0`. Die vier uebrigen Laufzeitbibliotheken waren bereits byteidentisch zum getesteten Kandidaten. Die Installation enthaelt echte Dateien und haengt nicht von Symlinks in die Benchmarkverzeichnisse ab. `ORIGIN.txt` dokumentiert Herkunft und Backup.

Der vollstaendige vorherige Worker liegt als Backup unter `/home/andi/src/agollm/runtime/llama-build-before-perf-fixes-20261007T091306Z`. Alle 14 Assets und alle 12 Konfigurationsdateien blieben laut Hashvergleich unveraendert. Es wurden keine Parameter neu abgestimmt.

Pruefung nach dem Neustart, abgeschlossen um 09:14:50 UTC:

- Installierte Dateien stimmen mit dem vorbereiteten Paket ueberein; Bibliotheksabhaengigkeiten werden vollstaendig aufgeloest.
- Die geladenen Laufzeitdateien des Workers wurden ueber `/proc/3506682/maps`, Inodes und SHA256 gegen die Installation geprueft. Alle neun Laufzeitdateien entsprechen dem getesteten Kandidaten; keine Bibliothek wird aus einem Benchmarkverzeichnis geladen.
- Router, LLM-, ASR-, Embedding- und Decision-Worker antworten auf ihre Health-Checks jeweils mit HTTP 200 und `status: ok`.
- Eine Chat-Anfrage mit `ling-tiny` ueber `http://127.0.0.1:8080/v1/chat/completions` lieferte die angeforderte Antwort `OK`. Das bestaetigt den Weg durch agollm bis zur Generierung; es ist kein neuer Durchsatzbenchmark der grossen Modelle.

Belege: [Deployment-Manifest](benchmark-results/perf-review-20261007/deployment/manifest.json), [Laufzeitvalidierung](benchmark-results/perf-review-20261007/deployment/validation.json), [API-Testantwort](benchmark-results/perf-review-20261007/deployment/smoke-response.json).

Damit sind die erhaltenen Fixes implementiert, getestet und in agollm aktiv. Die oben dokumentierten Leistungsgrenzen gelten weiterhin: Ein allgemeiner Gewinn von 3-5 TPS ist nicht nachgewiesen; Lookahead-Diagnostik und eine gesonderte Top-K-Auswahl fuer 512-Experten-Decode bleiben moegliche weitere Arbeiten.

## Schnellere Modellwechsel im Router, 2026-10-07

### Ursache und implementierte Aenderung

Der Router forderte den gemeinsamen Busy-Leistungsmodus bisher fuer Sprach-/CPU-Arbeit an, aber nicht fuer einen LLM-Wechsel. Der llama-Worker initialisiert seinen eigenen Power-Controller erst nach dem Modellladen. Damit konnten sowohl die Bereinigung des alten Modells als auch Metadaten, Gewichtsuebertragung und Warmup im Battery-Profil laufen.

In [agollm/internal/app/app.go](../agollm/internal/app/app.go) haelt `AcquireLLM` jetzt innerhalb des vorhandenen Ladezweigs `a.Power.Acquire()` bis zur Rueckkehr aus `Ensure`. Der Guard umfasst das Entladen, Dateivorbereitung, Prozessstart und die Bereitschaftspruefung. Er wird bei Erfolg, Fehler und Abbruch freigegeben; der konfigurierte Idle-Timer gilt unveraendert. Bereits residente Modelle und das Warten auf einen Scheduler-Platz loesen keinen neuen Guard aus. Der gemeinsame Marker verhindert zudem, dass der alte Worker waehrend des Wechsels wieder auf Battery umstellt.

Die Produktcodeaenderung ist eine zusaetzliche Anweisung und ein aktualisierter Kommentar. Keine Aenderung an Modellparametern, Warmup, Quantisierung, KV-Cache oder llama-Laufzeitbibliotheken. Die Testhelper verwenden jetzt einen temporaeren GPU-Lock und deaktivieren echte Power-Kommandos.

### Messungen und Grenzen

Gemessen wurde die Antwortzeit von `POST /router/v1/preload`, also einschliesslich Entladen, Laden, Warmup und Bereitschaftspolling. Jede Serie wechselte von Ling zu LFM, zu Qwen und zurueck zu Ling. Drei Sekunden Abstand lassen den bestehenden Idle-Timer ablaufen. Reihenfolge: urspruenglicher Router, derselbe Router mit manuell gehaltenem Busy-Marker, Referenz, Busy-Marker, Referenz; danach drei Serien mit dem neu gebauten Router ohne manuellen Guard. Insgesamt 24 erfolgreiche Wechsel. Builds und Tests liefen nicht gleichzeitig mit den Messungen.

| Zielmodell / Wechsel | Urspruenglicher Router, aufgewaermte Serien B/C | Diagnose mit gehaltenem Leistungsmodus A/B | Installierter Router A/B/C |
| --- | --- | --- | --- |
| LFM2.5-1.2B, von Ling | 2.105 / 1.973 s | 1.593 / 1.287 s | 2.750 / 1.304 / 1.830 s |
| Qwen3.6-35B-A3B, von LFM | 13.371 / 13.581 s | 8.335 / 5.871 s | 11.326 / 18.192 / 7.149 s |
| Ling-tiny, von Qwen | 8.542 / 9.156 s | 5.722 / 5.325 s | 5.035 / 5.941 / 5.058 s |

Die erste Referenzserie benoetigte 2.933 / 37.013 / 9.731 Sekunden. Sie ist keine warme Referenz. Die erste Serie nach Installation folgte einem Dienstneustart mit erneut gestarteten Hintergrundworkern; Qwens vorhandenes `freeVega` arbeitete dabei teilweise parallel zum Laden.

Der Diagnosevergleich ergibt fuer Qwen 13.476 gegen 7.103 Sekunden Median und fuer Ling 8.849 gegen 5.523 Sekunden. Die beobachtete Beschleunigung ist aber kein pauschales Versprechen fuer jeden Speicherzustand: Physische Reads wurden erst ab Kandidat B erfasst, fuer die frueheren Serien ist gleicher Dateicache-Zustand nicht nachgewiesen. Im installierten Router las Qwen in B rund 15.01 GB physisch und brauchte 18.192 Sekunden; in C waren es 0.89 GB und 7.149 Sekunden. Ling las in B/C 4.92 / 4.79 GB und brauchte trotzdem nur 5.941 / 5.058 Sekunden. Kaltes Nachladen bleibt ein eigenstaendiger Engpass.

Auch das Entladen profitiert teilweise: Bei Qwen lag das beobachtete Verschwinden des alten Prozesses in Referenz B/C bei 1.519 / 1.539 Sekunden, mit Diagnose-Guard bei 0.736 / 0.741 Sekunden und im installierten Router bei 0.427 / 0.859 / 0.804 Sekunden. Das ist eine 20-ms-Prozessbeobachtung ab Anfragebeginn und enthaelt bei aktivem Guard auch dessen Power-Kommando, keine isolierte CUDA-Free-Messung. Bei kleinen alten Modellen ist das Beenden bereits kurz; dort kann der zusaetzliche Power-Aufruf einen Teil des Vorteils aufbrauchen.

Die 20-/30-Sekunden-Werte in `Proc.Stop` sind maximale Wartezeiten, keine festen Pausen. Sie wurden nicht verkuerzt. Session-GC und Server-Queue werden beim Shutdown bereits direkt geweckt. Ein erzwungenes sofortiges Kill ist fuer die gemessenen normalen Wechsel nicht erforderlich.

Rohdaten: [results.json](benchmark-results/model-switch-20261007/results.json), [results.csv](benchmark-results/model-switch-20261007/results.csv). Jede Serie enthaelt ausserdem die Serverlogs, Prozesswechsel und Zeitstempel in ihrem JSON unter `benchmark-results/model-switch-20261007/`.

### Validierung und aktiver Stand

- Neuer [Regressionstest](../agollm/internal/app/power_test.go): Busy-Marker und Kommando vor Ladebeginn, Freigabe nach Erfolg/Fehler/Abbruch, kein erneutes Laden oder Power-Kommando bei residentem Modell. Alle drei Unterfaelle schlagen mit dem alten Produktcode erwartungsgemaess am fehlenden Busy-Marker fehl und bestehen mit dem Fix.
- `go test -race` fuer `internal/app`, `internal/api`, `internal/llama`, `internal/proc`, `internal/scheduler` und `internal/power` bestanden; Build, Konfigurationspruefung und `git diff --check` bestanden.
- Der neue `ai-routerd` wurde installiert und sein Hash gegen `/proc/<pid>/exe` verifiziert. Backup: `/home/andi/src/agollm/runtime/ai-routerd-before-model-switch-20261007T092955Z`.
- Nach den Tests wurden die urspruenglichen Hintergrundworker wieder gestartet. Router, LLM, ASR, Embedding und Decision bestanden alle Health-Checks. Ling-tiny ist wieder geladen, eine Anfrage ueber die agollm-Chat-API lieferte `OK`, und nach dem Idle-Timer blieb kein lebender Busy-Marker zurueck.
- Alle Konfigurationen, Assets und neun llama-Laufzeitdateien sind laut Hashvergleich unveraendert. Die zuvor installierten Inferenzfixes bleiben aktiv.

Belege: [Tests](benchmark-results/model-switch-20261007/tests.json), [Build](benchmark-results/model-switch-20261007/build.json), [Installation und Backup](benchmark-results/model-switch-20261007/deployment.json), [abschliessende Validierung](benchmark-results/model-switch-20261007/final-validation.json).

### Weiteres Potenzial

1. Qwen versucht vor dem Target-Laden eine Draft-Speichermessung, die beim aktuellen DFlash-Loader ohne Target-Kontext immer fehlschlaegt. Der Abschnitt kostet in diesen Logs etwa 0.6 Sekunden mit Busy-Profil bzw. 1.4 Sekunden im Referenzlauf. Eine fruehe Pruefung der tatsaechlichen Draft-Architektur koennte diese Arbeit vermeiden. Nicht implementiert: Ein pauschales Ueberspringen anhand des DFlash-Flags waere bei gemischten MTP-Konfigurationen zu breit und koennte eine heute erfolgreiche VRAM-Reservierung entfernen.
2. `warmFiles` liest synchron bis zu 8 MiB pro Datei nach dem Entladen. Ueberlappung mit der alten Prozessbereinigung ist ein moeglicher kleiner Hebel, aber noch nicht isoliert gemessen.
3. Die Bereitschaft wird alle 200 ms abgefragt. Kuerzeres bzw. ereignisgesteuertes Warten kann hoechstens diesen Polling-Anteil sparen; es erklaert keine mehrsekundigen Ladezeiten.
4. Fuer die grossen Modelle bleibt die Speicherresidenz entscheidend. Weniger Prefaulting oder abgeschaltetes Warmup koennte Ladezeit nur in die erste Anfrage verschieben. Solche Parameter wurden nicht geaendert. Nex und Kolibri wurden in dieser Wechselrunde nicht separat vermessen.

## Offene Punkte der Spielerstellung abgeschlossen, 2026-10-07

### Workspace-Lesen und Reparaturen

Die bisherige Sperre nach zwei Leseaufrufen pro Datei verhinderte auch legitimes Nachlesen nach Aenderungen und das Lesen weiterer Abschnitte. In `agollm/internal/tools/research.go` gilt das Limit jetzt fuer zwei erfolgreiche identische Leseanfragen desselben Bereichs. Fehler zaehlen nicht. Erfolgreiche Schreib-/Editieroperationen setzen die Sperren der betroffenen Datei zurueck. Ein veralteter Zeilenanker erlaubt ebenfalls erneutes Lesen, weil er eine zwischenzeitliche Aenderung bestaetigt. Ausgefuehrte Python-Kommandos invalidieren alle lokalen Lesezaehler, auch bei einem Fehlerexit oder Timeout; solche Programme koennen Dateien bereits veraendert haben.

`workspace_read` kann jetzt auch lange Einzelzeilen vollstaendig in Abschnitten liefern. `next_offset_chars` ist ein fortschreitender Unicode-Zeichencursor; `partial_start` und `partial_end` kennzeichnen unvollstaendige Zeilen. Die Anker beziehen sich weiter auf die gesamte Zeile. Eine abgeschnittene letzte Zeile wird korrekt als `truncated` gemeldet. Die bisherigen Laengen-, Pfad- und Schreibschutzgrenzen bleiben bestehen.

Die neuen Paginierungstests scheiterten am bisherigen Code und bestehen mit der Korrektur. Sie pruefen lange letzte Zeilen, Unicode, CRLF, exakte Abschnittsgrenzen, leere Dateien, EOF und kleine Leselimits. Ein Integrationstest mit echten Workspace-Dateien und Werkzeugen durchlaeuft elf gesteuerte Modellantworten: Erstellen, zweimal Lesen, Editieren, erneut zweimal Lesen, externe Aenderung, Ablehnung eines veralteten Edits, erneutes Lesen, korrigierter Edit und abschliessender Dateivergleich. Dabei ist nur der Modellserver simuliert.

### Beide vorhandenen Spiele repariert

- Aeltere Version, `924cb.../workspace/index.html`: fehlendes `Game.sfx` initialisiert, Audio erst nach Benutzeraktion, 55 korrekt positionierte Gegner, konsistente Geschwindigkeiten in Sekunden, begrenzte Projektile, pixelweise zerstoerbare Schilde, UFO-Bonus, Lebensverlust mit Schutzzeit, Pause, Bodenkontakt, Levelwechsel und Neustart. Der vorherige Startabsturz wurde vor der Korrektur im Browser bestaetigt. Punkte/Leben sind auf kleinen Displays lesbarer; Touch-Knoepfe passen auch im Querformat in den sichtbaren Bereich.
- Neuere Version, `85ed.../space_invaders.html`: fehlende Audioeffekte, vier Schutzschilde, UFO, Pause und Bodenkontakt-Game-over ergaenzt. Dazu kommen vier Gegnertypen mit 55 Gegnern, A/D/Z-Steuerung, ein Spielerschuss gleichzeitig, Schutzzeit nach Treffern, Leveluebergang, Touch-Steuerung und ein einzelner Animationsloop mit festen Simulationsschritten. Der vorherige seitliche Ueberlauf auf dem Handy ist behoben. Die bestehende Retrogestaltung und die jeweils einzelne selbstenthaltene HTML-Datei bleiben erhalten.

### Verifikation und Installation

- 275 Tests und Untertests in `internal/tools`, `internal/tools/workspace`, `internal/routing`, `internal/api`, `internal/app` und `internal/uiapi` mit `go test -race` bestanden. Router-Build und `git diff --check` bestanden.
- Beide Spiele bestehen jeweils vier Chromium-Pruefungen: Desktop, Mobil, `sandbox="allow-scripts"` wie in agollms Vorschau und fehlende Audio-Unterstuetzung. Geprueft wurden Start, echte Tastatur-/Touch-Eingaben, Schusslimit, beide Richtungen der Schilderosion, Alien-/UFO-Treffer, Lebensverlust, Schutzzeit, Pause, naechste Welle, Bodenkontakt und Neustart. Keine unbehandelten JavaScript-Fehler. Eine zusaetzliche Darstellungskontrolle bestaetigt fuer beide Spiele bei 1280x900, 390x844 und 844x390, dass Canvas und Bedienelemente vollstaendig sichtbar sind.
- Der Simulationsvergleich der neueren Version ergibt bei 30, 60 und 120 Hz jeweils 300 Pixel Bewegung pro Sekunde. Das ist eine Zeitintegrationspruefung, kein GPU-Leistungsbenchmark.
- Getesteter Router und Spiele sind installiert. Der Routerhash `96324e6fdadbc8971da3395f61e9f2867046f3ff555fe9691d7b84c7678a69cd` stimmt mit dem laufenden Prozess ueberein. Die ueber die Workspace-API ausgelieferten Spieldateien entsprechen exakt den geprueften Dateien. Router, LLM, ASR, Embedding und Decision bestanden ihre Health-Checks.
- Backup des vorherigen Routers und beider Spieldateien: `/home/andi/src/agollm/runtime/before-game-repair-20261007T115915Z`. Konfigurationen, Modellparameter, Assets und alle neun llama-Laufzeitdateien sind per Hashvergleich unveraendert; die vorherigen Inferenz- und Modellwechselkorrekturen bleiben aktiv.

Belege: [Go-Tests](benchmark-results/game-repair-20261007/tests.json), [Browser-Verhalten](benchmark-results/game-repair-20261007/after/browser.json), [Darstellung](benchmark-results/game-repair-20261007/after/layout.json), [Installationsmanifest](benchmark-results/game-repair-20261007/deployment.json). Screenshots und gesicherte Ausgangsdateien liegen unter `benchmark-results/game-repair-20261007/`.

### Live-Erstellung und Reparatur ueber die aktive API

Mit dem tatsaechlich laufenden `ling-tiny` wurde in einer eigenen temporaeren Testsitzung ein kleines Klickspiel erzeugt. Der absichtlich vorgegebene Testfehler zaehlte pro Treffer zwei Punkte. Das Modell schrieb und las die Datei; der Browser bestaetigte Start, zwei Treffer, Reset und erneuten Start. Anschliessend erhielt das Modell nur den Fehlerbericht und reparierte die Datei per `workspace_edit` auf einen Punkt pro Treffer. Es las die Datei danach erneut. Die zweite Browserpruefung lud die tatsaechlich von agollm ausgelieferte Datei in der Vorschau-Sandbox und bestaetigte die korrigierte Wertung sowie Start/Reset ohne JavaScript-Fehler.

Erstellung dauerte 16.995 Sekunden, Reparatur 11.053 Sekunden. Dabei unterliefen dem Modell zwei reale Werkzeugfehler: zuerst ein unvollstaendiger Zeilenanker, danach ueberlappende Edit-Operationen. Beide wurden abgefangen; das Modell korrigierte die Aufrufe und fuehrte schliesslich genau einen gueltigen Edit aus. Der Lauf belegt auch die Erholung nach Werkzeugfehlern. Er ersetzt keine Qualitaetsgarantie fuer beliebige kuenftige Modellprogramme oder einen erneuten autonomen Gesamtaufbau des grossen Space-Invaders-Spiels; dessen vorhandene Dateien wurden separat repariert und geprueft.

Belege: [Live-Anfragen und Antworten](benchmark-results/game-repair-20261007/live-repair.json), [Browser vor Reparatur](benchmark-results/game-repair-20261007/live-browser-create.json), [Browser nach Reparatur](benchmark-results/game-repair-20261007/live-browser-repair.json), [Werkzeugprotokoll](benchmark-results/game-repair-20261007/live-workspace.log).

Die temporaere Testsitzung und ihre Workspace-Datei wurden anschliessend entfernt; die Nachweise bleiben im Benchmarkverzeichnis. Abschliessend am 2026-10-07 um 12:03 UTC: alle fuenf Health-Checks erfolgreich, Ling-tiny geladen, Warteschlange leer, kein lebender Busy-Marker uebrig. Details: [Abschlusspruefung](benchmark-results/game-repair-20261007/final-validation.json).
