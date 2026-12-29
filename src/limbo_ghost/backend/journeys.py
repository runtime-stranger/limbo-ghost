"""Sentences, film worlds and quantum readings that change with every recording.

A fingerprint of the signal picks among many written variants, and the measured
numbers fill them in. The same file always tells the same story; another file,
even of the same state, tells another one.

The quantum list is a set of thought experiments. It names what physics has
established and what is speculation, and never claims to measure an afterlife.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Sequence
from typing import Any, TypeVar

import numpy as np

from limbo_ghost.backend.portrait import stamp
from limbo_ghost.backend.situations import MORE

Pair = tuple[str, str]
T = TypeVar("T")


def fingerprint(data: np.ndarray) -> int:
    """Return a number that belongs to this signal alone."""
    row = np.atleast_2d(data)[0]
    step = max(1, row.size // 4000)
    return zlib.crc32(np.round(row[::step], 1).astype(np.float32).tobytes())


def pick(seed: int, slot: str, options: Sequence[T]) -> T:
    """Choose one option for a place in the report, always the same for one signal."""
    return options[zlib.crc32(f"{seed}:{slot}".encode()) % len(options)]


def shuffled(seed: int, slot: str, options: Sequence[T]) -> list[T]:
    """Order the options by the fingerprint, so one report never repeats a sentence."""
    order = sorted(range(len(options)), key=lambda i: zlib.crc32(f"{seed}:{slot}:{i}".encode()))
    return [options[i] for i in order]


# ------------------------------------------------------ measured comparisons

_NOTES: tuple[Pair, ...] = (
    ("la", "A"), ("si bemol", "B flat"), ("si", "B"), ("do", "C"), ("do diyez", "C sharp"),
    ("re", "D"), ("mi bemol", "E flat"), ("mi", "E"), ("fa", "F"), ("fa diyez", "F sharp"),
    ("sol", "G"), ("sol diyez", "G sharp"),
)


def _number(v: float, lang: str) -> str:
    text = f"{v:,.0f}"
    return text.replace(",", ".") if lang == "tr" else text


def comparisons(p: dict[str, Any], lzc: float) -> list[Pair]:
    """Turn this recording's own measurements into pictures. Every line is arithmetic."""
    f, r = p["features"], float(p["rate"])
    uv, gap = max(float(f["rms_uv"]), 0.0), round(abs(p["peak_s"] - p["calm_s"]))
    slow, fast = 100 * p["slow"], 100 * float(f["beta"] + f["gamma"])
    out: list[Pair] = [
        (f"En parlak an ile en sessiz an arasında {gap} saniye var; bu kaydın bütün hikâyesi o aralıkta geriliyor.",
         f"{gap} seconds lie between the brightest and the quietest moment; the whole story is strung between them."),
        (f"Sinyalin yeni şey söyleme oranı yüzde {100 * lzc:.0f}; geri kalanı kendini tekrarlayan bir nakarat.",
         f"The signal says something new {100 * lzc:.0f} percent of the time; the rest is a refrain."),
        (f"Yüz birim enerjinin {slow:.0f} birimi yavaş, {fast:.0f} birimi hızlı dalgalarda; bu oran bu kaydın parmak izi.",
         f"Of a hundred units of energy, {slow:.0f} sit in slow waves and {fast:.0f} in fast ones: the mark of this recording."),
        (f"Kaydın dönüm saniyesi {stamp(p['peak_s'])}. Orayı ileri geri sar; hikâye orada nefes alıyor.",
         f"The hinge of this recording is {stamp(p['peak_s'])}. Rewind there; that is where the story breathes."),
        (f"{stamp(p['calm_s'])} anında sinyal neredeyse fısıldıyor; sessizlik burada boşluk değil, bir ölçüm.",
         f"At {stamp(p['calm_s'])} the signal almost whispers; silence here is a measurement, not a gap."),
    ]
    if uv >= 1:
        times = 1.5e6 / uv
        out.append((
            f"Ortalama gerilim {uv:.0f} mikrovolt: bir kalem pilin yaklaşık {_number(round(times, -3), 'tr')} kat altında, yine de okunabiliyor.",
            f"The average voltage is {uv:.0f} microvolts, some {_number(round(times, -3), 'en')} times below an AA battery, and still legible."))
    if r >= 0.5:
        laps = 299_792 / r / 40_075
        note = _NOTES[round(12 * math.log2(r / 440)) % 12]
        out += [
            (f"Bu dalgayı kulağın duyacağı oktava taşısan yaklaşık “{note[0]}” notasını verirdi.",
             f"Lifted into the octaves an ear can hear, this wave would sound close to the note {note[1]}."),
            (f"Tek bir dalga tamamlanırken ışık Dünya’nın çevresini yaklaşık {laps:.1f} kez dolanır; beyin için bu bir göz kırpması bile değil.",
             f"While one wave completes, light circles the Earth about {laps:.1f} times; for the brain it is less than a blink."),
            (f"Dakikada 70 atan bir kalbin her vuruşuna bu kayıtta yaklaşık {r * 60 / 70:.0f} dalga düşerdi.",
             f"For a heart beating 70 times a minute, about {r * 60 / 70:.0f} of these waves would fit in each beat."),
            (f"Bu tempoyla bir saatte yaklaşık {_number(round(r * 3600, -2), 'tr')} dalga geçer; sen yalnızca küçük bir kıyısına bakıyorsun.",
             f"At this pace about {_number(round(r * 3600, -2), 'en')} waves pass in an hour; you are looking at a small stretch of shore."),
        ]
    return out


# ----------------------------------------------------------- the lists of ten

# Other openings for the readings whose first sentence does not depend on the state.
READ_POOL: dict[int, tuple[Pair, ...]] = {
    1: (("Orkestra şefi sahnede mi? Düzen sürdükçe içeride birinin dinliyor olması daha akla yatkındır.",
         "Is the conductor still on stage? As long as order holds, a listener inside is more plausible."),
        ("Deneyim bir alev gibidir: biçimi titrer ama yakıtı düzenli etkinliktir.",
         "Experience is like a flame: its shape flickers, but ordered activity is its fuel."),
        ("Bir evin dolu olduğunu ışığın yanmasından değil, ışıkların düzenli gezinmesinden anlarsın.",
         "You can tell a house is lived in not by a light, but by lights that move with purpose.")),
    2: (("Farkındalık tek bir odada oturmaz; odalar birbirini duydukça belirir.",
         "Awareness does not sit in one room; it appears as the rooms hear each other."),
        ("Bir cümleyi anlamak için harflerin aynı anda orada olması gerekir; bölgeler için de öyledir.",
         "To grasp a sentence all its letters must be present at once; the same goes for regions."),
        ("Pencere camı iki şeyden yapılır: bölgeler arası uyum ve sinyalin zenginliği.",
         "This window has two panes: agreement between regions and the richness of the signal.")),
    3: (("Sahnenin arkasında dekor değiştirenler vardır; perde kapalıyken de çalışırlar.",
         "Stagehands change the scenery behind the curtain, and they work while it is closed."),
        ("Adını kalabalıkta duyunca başını çeviren şey, sen fark etmeden önce işini bitirmiştir.",
         "Whatever turns your head at your own name in a crowd has finished before you notice."),
        ("Bilinçaltı sessiz değildir; yalnızca söz almadan konuşur.",
         "The unconscious is not silent; it only speaks without asking for the floor.")),
    5: (("Dinginlik, dalganın küçülmesi değil, bir sonrakinin nereye geleceğinin belli olmasıdır. Duygunun kendisi EEG’den okunamaz.",
         "Calm is not a smaller wave but knowing where the next one will land. The feeling itself cannot be read from EEG."),
        ("Bir göl durgunken bile kıpırdar; aranan şey kıpırtısızlık değil, telaşsızlıktır. EEG duyguyu doğrudan göstermez.",
         "Even a still lake moves; what counts is the lack of hurry, not of motion. EEG does not show feeling directly."),
        ("Ritim telaşsızsa beden de çoğu kez öyledir; ama yüzdeki huzuru hiçbir elektrot göremez.",
         "Where the rhythm is unhurried, the body often is too; but no electrode sees peace on a face.")),
    6: (("Beynin tek bir saati yoktur; saniyeyi dalgalar birlikte kurar, dalga değişince saniye de değişir.",
         "The brain has no single clock; waves build the second together, and when they change it changes."),
        ("Beklerken uzayan dakika ile sevinirken kaçan saat aynı takvimdendir; fark içerideki ritimdedir.",
         "The minute that stretches and the hour that flees share one calendar; the difference is the rhythm inside."),
        ("Zaman burada ölçülen değil, dokunan bir şeydir.",
         "Here time is woven rather than measured.")),
    7: (("Dünya kapıyı çalar; talamus kapıcısı bazen açar, bazen hiç duymamış gibi yapar.",
         "The world knocks; the thalamus at the door sometimes opens and sometimes pretends not to hear."),
        ("Kopuş bir yok oluş değildir: radyo kapanmaz, sesi kısılır.",
         "Detachment is not disappearance: the radio is turned down, not off."),
        ("Bir sualtı dalgıcı yüzeyi görür ama sesleri seçemez; bilinç de bazen böyle uzaklaşır.",
         "A diver sees the surface but cannot make out the voices; consciousness can drift like that.")),
    9: (("Bu kayıt, bir konser salonunu dışarıdan duvara kulak dayayarak dinlemektir.",
         "This recording is like following a concert with one ear against the outer wall."),
        ("Elektrotlar kabuğun sesini alır; hipokampusun fısıltısı çoğu kez yolda kaybolur.",
         "Electrodes pick up the cortex; the whisper of the hippocampus is mostly lost on the way."),
        ("Haritanın boş yerleri boş arazi değildir, henüz ölçülmemiş arazidir.",
         "The blank parts of a map are not empty land, only land not yet measured.")),
}

# A little-known fact for each medical finding.
MED_POOL: dict[int, tuple[Pair, ...]] = {
    1: (("İlk insan EEG’sini 1924’te Hans Berger kaydetti; bir çizgiye inanılması yıllar aldı.",
         "Hans Berger recorded the first human EEG in 1924; it took years for the line to be believed."),
        ("EEG’nin gücü zamandadır: görüntülemenin saniyede gördüğünü o milisaniyede görür.",
         "EEG is strong in time: what imaging sees in seconds, it sees in milliseconds."),
        ("Kanal sayısı arttıkça ses yükselmez, yalnızca yönü daha iyi seçilir.",
         "More channels do not make the voice louder; they only tell its direction better.")),
    2: (("Kafatası bir perde gibidir: kabuktaki gerilimin yalnızca küçük bir bölümü saçlı deriye ulaşır.",
         "The skull is like a curtain: only a small part of the cortical voltage reaches the scalp."),
        ("Bu gerilimi üreten şey tek hücreler değil, aynı yöne bakan piramidal hücre kalabalığıdır.",
         "Single cells do not make this voltage; crowds of pyramidal cells facing the same way do."),
        ("Terli bir alın bile bu sayıyı oynatabilir; gerilim hep bağlamıyla okunur.",
         "Even a sweaty forehead can shift this number; voltage is always read in context.")),
    3: (("Alfa, gözler kapanınca arka kafada güçlenir; Berger’in gördüğü ilk ritim de buydu.",
         "Alpha strengthens at the back of the head when the eyes close; it was the first rhythm Berger saw."),
        ("Hareket etmeyi düşünmek bile, eli yöneten bölgedeki mü ritmini zayıflatabilir.",
         "Merely imagining a movement can weaken the mu rhythm over the region that guides the hand."),
        ("Alfa tepesi yaşla birlikte çoğu kez biraz yavaşlar; bu tek başına hastalık değildir.",
         "The alpha peak often slows a little with age; that alone is not an illness.")),
    4: (("Teta, hatırlarken ve yön bulurken de yükselebilir; yavaş olması her zaman uyku demek değildir.",
         "Theta can also rise while remembering and finding the way; slow does not always mean sleep."),
        ("Bebeklerde yavaş dalgalar uyanıkken de olağandır; aynı çizgi yaşa göre başka okunur.",
         "Slow waves are ordinary in awake babies; the same line reads differently by age."),
        ("Göz kırpma, delta gibi görünen büyük bir salınım bırakır; uzman önce onu ayıklar.",
         "A blink leaves a large swing that looks like delta; an expert sorts it out first.")),
    5: (("Bu eğim ritimlerin altındaki zemindir; uyanıklık arttıkça çoğu kez yatıklaşır.",
         "This slope is the ground beneath the rhythms; it usually flattens with wakefulness."),
        ("1/f düzeni yalnızca beyinde değil, nehir akışlarında ve müzikte de bulunur.",
         "The 1/f pattern appears not only in brains, but in river flows and music too."),
        ("Bazı araştırmacılar bu eğimi, uyarma ile frenleme dengesinin bir gölgesi sayar.",
         "Some researchers treat this slope as a shadow of the balance between excitation and inhibition.")),
    6: (("Sıfır çizgisi ile sessiz beyin aynı şey değildir: gerçek sessizlikte bile cihazın hışırtısı kalır.",
         "A zero line and a silent brain differ: even true silence leaves the hiss of the device."),
        ("Klinikte sessizlik kararı tek bir kayda değil, süreye, ısıya ve ilaçlara bakılarak verilir.",
         "Clinicians never judge silence from one trace; duration, temperature and drugs all count."),
        ("Prematüre bebeklerin EEG’sinde aralıklı sessizlikler gelişimin olağan parçası olabilir.",
         "In premature babies, intermittent silences can be an ordinary part of development.")),
    7: (("Beyin, bedenin yaklaşık ellide biri ağırlığındadır ama oksijenin yaklaşık beşte birini kullanır.",
         "The brain is about a fiftieth of the body's weight but uses about a fifth of its oxygen."),
        ("Ani dolaşım durmasında EEG çoğu araştırmada otuz saniyeden kısa sürede kaybolur.",
         "After abrupt circulatory arrest, most studies see the EEG vanish in under thirty seconds."),
        ("Kalp ile beyin arasındaki hat çift yönlüdür: her atış da kabukta küçük bir iz bırakır.",
         "The line between heart and brain runs both ways: each beat leaves a small trace in the cortex.")),
    8: (("İğcikler talamusta doğar ve öğrenilenlerin yerleşmesiyle ilişkilendirilir.",
         "Spindles are born in the thalamus and are linked with learning settling in."),
        ("İğcik düzeni kişiden kişiye değişir ama aynı kişide geceler boyunca şaşırtıcı ölçüde benzer kalır.",
         "Spindle patterns vary between people yet stay strikingly similar in one person night after night."),
        ("Adını iplik eğirme iğinden alır: ortası kalın, uçları ince bir dalga demeti.",
         "The name comes from the spinner's tool: a bundle of waves thick in the middle and thin at the ends.")),
    9: (("Saniyede üç kez yinelenen diken-dalga, çocukluk çağı absans nöbetlerinin klasik izidir.",
         "Spike-and-wave three times a second is the classic trace of childhood absence seizures."),
        ("Nöbetler arasında çekilen bir EEG tamamen olağan çıkabilir; bu yüzden tek kayıt yetmez.",
         "An EEG between seizures can look entirely ordinary, so one recording is not enough."),
        ("Diş fırçalamak bile EEG’de düzenli bir fırtına çizebilir.",
         "Even brushing teeth can draw a regular storm on an EEG.")),
    10: (("İki uzman aynı kayda bakıp farklı cümle kurabilir; güven yüzdesi bu payı saklamaz.",
          "Two experts can read one recording differently; the percentage does not hide that margin."),
         ("Bu sayı doğruluk değil, kurala benzerliktir.",
          "This number is resemblance to a rule, not truth."),
         ("En iyi ikinci görüş, aynı kişinin başka bir gün alınmış kaydıdır.",
          "The best second opinion is a recording of the same person on another day.")),
}


# ------------------------------------------------- the quantum list of ten

# title, how settled the physics is, shape in the 3D scene, three openings
_KNOWN: Pair = ("Fizikte yerleşik; bilinçle bağı gösterilmedi.",
                "Established physics; no link to consciousness has been shown.")
_OPEN: Pair = ("Tartışmalı kuram; kanıtlanmadı.", "A disputed theory, not proven.")
_IDEA: Pair = ("Yalnızca bir yorum; sınanamadı.", "An interpretation only, not testable so far.")
QUANTUM: tuple[tuple[Pair, Pair, str, tuple[Pair, Pair, Pair]], ...] = (
    (("Bilgi kaybolur mu?", "Is information ever lost?"), _KNOWN, "shells",
     (("Kapalı bir kuantum sisteminde bilgi silinmez, yalnızca çevreye dağılır; yakılan bir mektubun dumanı gibi, ilke olarak orada ama okunamaz.",
       "In a closed quantum system information is not erased, only scattered; like the smoke of a burnt letter, present in principle yet unreadable."),
      ("Fizikte “gizlenemezlik” teoremi, bir yerden silinen kuantum bilgisinin çevrede bulunduğunu söyler; bir kişinin orada sürdüğünü söylemez.",
       "The no-hiding theorem says quantum information missing here is found in the surroundings; it does not say a person lives on there."),
      ("Suya düşen mürekkep yok olmaz, dağılır. Atomların izi için bu doğru; “ben” için ne anlama geldiğini kimse bilmiyor.",
       "Ink in water is not destroyed, it spreads. That holds for atoms; what it means for a self, nobody knows."))),
    (("Dekoherans: hayalin dağılması", "Decoherence: the ghost disperses"), _KNOWN, "rain",
     (("Kuantum üst üste binmesi sıcak ve kalabalık yerlerde hemen dağılır; beyin tam da böyle bir yerdir.",
       "Quantum superposition disperses at once in warm, crowded places, and a brain is exactly that."),
      ("Tegmark’ın hesabına göre beyinde bu hal saniyenin on trilyonda birinden kısa sürer; bir düşünce için çok kısa.",
       "By Tegmark's estimate such a state lasts under a ten-trillionth of a second in the brain, far too short for a thought."),
      ("Hayalet görünmek için yalnızlık ister: her çarpışan molekül onu biraz daha sıradan kılar.",
       "To stay a ghost you need solitude: every molecule that bumps into you makes you more ordinary."))),
    (("Mikrotübül titreşimi (Orch-OR)", "Microtubule tremor (Orch-OR)"), _OPEN, "helix",
     (("Penrose ve Hameroff bilinci, sinir hücrelerinin iskeletindeki kuantum olaylarına bağlar. Eleştirenler bu hallerin çok çabuk dağıldığını söyler.",
       "Penrose and Hameroff tie consciousness to quantum events in the skeleton of nerve cells. Critics say those states vanish too fast."),
      ("Bu kurama göre her bilinç anı küçük bir çöküştür. Kurama inananlar da, EEG’nin bunu göremeyeceğini kabul etmek zorunda.",
       "In this theory each conscious moment is a small collapse. Even its supporters must grant that EEG cannot see it."),
      ("Hücrenin içindeki boru demetlerinde bir müzik olabilir mi? Soru güzel, yanıt hâlâ yok.",
       "Could there be music in the tubes inside a cell? A lovely question, still without an answer."))),
    (("Dolanıklık: uzaktaki eş", "Entanglement: the distant twin"), _KNOWN, "contact",
     (("Dolanık iki parçacık, ayrı düşse de tek bir bütün gibi davranır; ama bu yolla mesaj gönderilemez, öteden de haber alınamaz.",
       "Two entangled particles act as one whole however far apart; yet no message can be sent that way, and none received from beyond."),
      ("Beyin bölgelerinin birlikte salınması dolanıklık değildir; sıradan sinir yollarıyla olur. Benzerlik şiirde kalır.",
       "Brain regions swinging together is not entanglement; ordinary nerve paths do it. The likeness stays poetic."),
      ("Sevdiğimizle aramızda bir ip olduğu duygusu gerçektir; laboratuvardaki dolanıklık ise ondan çok daha kırılgandır.",
       "The feeling of a thread between us and those we love is real; entanglement in a lab is far more fragile."))),
    (("Tünelleme: duvarın ötesi", "Tunnelling: beyond the wall"), _KNOWN, "tunnel",
     (("Parçacıklar aşamayacakları bir engelin öbür yanında belirebilir; ama bir insan için bu olasılık pratikte sıfırdır.",
       "Particles can appear beyond a barrier they could not climb; for a person the odds are practically zero."),
      ("Ölüme yakın anlatılardaki tünel ile fizikteki tünelleme yalnızca aynı kelimeyi paylaşır; ilkini çoğunlukla görme sistemiyle açıklamaya çalışırız.",
       "The tunnel in near-death accounts and tunnelling in physics share only a word; the first is usually explained through vision."),
      ("Güneş, tünelleme sayesinde parlar. Duvarın ötesine geçmek evrende sıradan bir iştir, yalnızca bizim boyumuzda değil.",
       "The Sun shines thanks to tunnelling. Crossing the wall is routine in the universe, just not at our size."))),
    (("Zeno etkisi: bakılan an donar", "Zeno effect: the watched moment freezes"), _KNOWN, "hourglass",
     (("Çok sık ölçülen bir kuantum hali değişmekte zorlanır; gözlenen çaydanlık gerçekten kaynamaz.",
       "A quantum state measured very often struggles to change; the watched pot truly does not boil."),
      ("Son an sonsuza uzar mı? Zeno etkisi atomlarda görüldü; yaşanan zamanı uzattığına dair kanıt yok.",
       "Does the last moment stretch forever? The Zeno effect is seen in atoms; nothing shows it stretches lived time."),
      ("Oku her an fotoğraflarsan hep duruyor görünür. Zeno’nun oku bugün laboratuvarda, atomların üstünde uçuyor.",
       "Photograph an arrow at every instant and it always seems still. Zeno's arrow now flies in the lab, among atoms."))),
    (("Çok dünyalar: açık kalan dal", "Many worlds: the branch left open"), _IDEA, "network",
     (("Everett’in yorumunda her olasılık kendi dalında gerçekleşir. Bir dalda sürmek, bu daldaki kaybı geri getirmez.",
       "In Everett's reading every possibility happens on its own branch. Going on in one does not undo a loss in this one."),
      ("“Kuantum ölümsüzlüğü” bir düşünce deneyidir, bir vaat değil; fizikçilerin çoğu onu ciddi bir öngörü saymaz.",
       "Quantum immortality is a thought experiment, not a promise; most physicists do not treat it as a prediction."),
      ("Yolun çatallandığı her yerde öbür yolu da yürüyen biri varsa, onunla konuşmanın bilinen bir yolu yok.",
       "If someone also walks the other path at each fork, there is no known way to speak with them."))),
    (("Holografik ilke: yüzeydeki iz", "Holographic principle: the trace on the surface"), _OPEN, "slit",
     (("Bazı kuramlarda bir hacmin bilgisi yüzeyine yazılabilir. Bu fikir kara deliklerden doğdu, beyinlerden değil.",
       "In some theories the information of a volume can be written on its surface. The idea came from black holes, not brains."),
      ("EEG de derindekini yüzeyden okumaya çalışır; ama hologramın tersine, yüzeyde bilginin çoğu eksiktir.",
       "EEG too tries to read depth from a surface; unlike a hologram, most of the information is missing there."),
      ("Bir kıyıdaki köpükten denizin bütününü yazabilir misin? Kuramcılar bazı evrenler için evet diyor; bizimki için henüz bilinmiyor.",
       "Could you write the whole sea from foam on a shore? Theorists say yes for some universes; for ours it is unknown."))),
    (("Landauer sınırı: unutmanın ısısı", "Landauer's limit: the heat of forgetting"), _KNOWN, "dissolve",
     (("Bir bit bilgiyi silmek en az bir miktar ısı açığa çıkarır; beden sıcaklığında yaklaşık 3×10⁻²¹ joule. Unutmanın bile bedeli var.",
       "Erasing one bit releases a least amount of heat, about 3×10⁻²¹ joules at body temperature. Even forgetting has a price."),
      ("Hatıralar uçup gitmez, ısıya karışır. Bu bir teselli değil, ölçülmüş bir fizik sonucudur.",
       "Memories do not fly away, they turn to heat. That is not a consolation but a measured result of physics."),
      ("Sönen her düzen odayı ölçülemeyecek kadar az ısıtır; vedanın fizikteki karşılığı budur.",
       "Every order that fades warms the room by an amount too small to measure; that is farewell in physics."))),
    (("Genel kuantum yorumu", "Overall quantum view"), _IDEA, "mandala",
     (("Kuantum fiziği ölümden sonrasını ne kanıtlar ne çürütür; yalnızca “imkânsız” ve “kesin” demeden önce durmayı öğretir.",
       "Quantum physics neither proves nor disproves an afterlife; it only teaches us to pause before saying impossible or certain."),
      ("Skor, bu kaydın dokuz kavrama benzerliğinin ortalamasıdır. Bir ihtimal hesabı değildir.",
       "The score averages this recording's likeness to the nine ideas. It is not a probability."),
      ("Denklemlerde ölüm diye bir işaret yok; yalnızca değişim var. Gerisi fiziğin değil, insanın sorusudur.",
       "There is no sign for death in the equations, only change. The rest is a human question, not one of physics."))),
)


def quantum_readings(
    seed: int, seal: dict[str, Any], plv: float, lzc: float, ent: float, collapse: float,
    changes: int,
) -> list[dict[str, Any]]:
    """Ten thought experiments, scored by how much this signal resembles each idea."""
    f = seal["features"]
    rep, gamma, slow = float(f["rhythmicity"]), float(f["gamma"]), float(seal["slow"])
    r, gap = float(seal["rate"]), round(abs(seal["peak_s"] - seal["calm_s"]))
    pc = lambda v: f"{100 * v:.1f}"  # noqa: E731
    rows: list[tuple[float, Pair]] = [
        (0.25 + 0.6 * lzc * (1 - 0.5 * collapse),
         (f"Bu kaydın çeşitliliği yüzde {pc(lzc)}: dağılacak o kadar çok desen var.",
          f"The diversity of this recording is {pc(lzc)} percent: that much pattern to scatter.")),
        (0.2 + 0.7 * ent,
         (f"Bu sinyalin dağınıklığı {ent:.3f}; dalga {'dağılmaya' if ent > 0.5 else 'toplu kalmaya'} yakın.",
          f"The disorder of this signal is {ent:.3f}; the wave leans towards {'dispersing' if ent > 0.5 else 'holding together'}.")),
        (0.12 + 1.6 * gamma + 0.3 * lzc,
         (f"Hızlı gama payı yüzde {pc(gamma)}. EEG hücrenin içini duymaz; bu yalnızca bir gölge.",
          f"Fast gamma makes up {pc(gamma)} percent. EEG does not hear inside a cell; this is only a shadow.")),
        (0.9 * plv,
         (f"Burada iki bölge yüzde {pc(plv)} uyumda.", f"Here two regions are {pc(plv)} percent in step.")),
        (0.12 + 0.75 * collapse,
         (f"Bu kayıtta gerilimin yüzde {pc(collapse)} kadarı geri çekiliyor: duvar o kadar yüksek.",
          f"In this recording {pc(collapse)} percent of the voltage withdraws: the wall is that high.")),
        (0.1 + 0.8 * min(rep, 1.0),
         (f"Dalga kendini yüzde {pc(min(rep, 1.0))} aynılıkla yineliyor; en sessiz an {stamp(seal['calm_s'])}.",
          f"The wave repeats with {pc(min(rep, 1.0))} percent sameness; its stillest moment is {stamp(seal['calm_s'])}.")),
        (min(0.92, 0.18 + 0.12 * changes + 0.35 * lzc),
         (f"Bu kayıt {changes} kez hal değiştiriyor; her biri düşüncede bir çatal." if changes else
          "Bu kayıt hiç hal değiştirmiyor; burada tek bir dal görünüyor.",
          f"This recording changes state {changes} times; each is a fork in the thought." if changes else
          "This recording never changes state; a single branch is in view.")),
        (0.15 + 0.6 * slow * (1 - 0.4 * collapse),
         (f"Derinden gelen yavaş dalgaların payı yüzde {pc(slow)}; yüzeyde bunların yalnızca izi var.",
          f"Slow waves from the depths make up {pc(slow)} percent; the surface holds only their trace.")),
        (0.15 + 0.5 * collapse + 0.25 * (1 - lzc),
         (f"En güçlü an ile en sessiz an arasında {gap} saniye geçiyor; kaybolan gerilim yüzde {pc(collapse)}.",
          f"{gap} seconds pass between the strongest and the stillest moment; {pc(collapse)} percent of the voltage is lost.")),
    ]
    mean = sum(min(0.95, max(0.02, s)) for s, _ in rows) / len(rows)
    beat = (f"Bu kaydın temposu saniyede {r:.1f} dalga, düzeni yüzde {pc(1 - ent)}.", f"This recording runs at {r:.1f} waves a second and is {pc(1 - ent)} percent orderly.")
    rows.append((mean, beat if r >= 0.5 else
                 ("Bu kayıtta sayılabilir bir tempo yok.", "This recording has no countable pace.")))
    out = []
    for i, ((title, basis, form, texts), (score, own)) in enumerate(zip(QUANTUM, rows, strict=True), 1):
        text = pick(seed, f"q{i}", texts)
        out.append({
            "id": i, "form": form, "score": round(float(np.clip(score, 0.02, 0.95)), 3),
            "title_tr": title[0], "title_en": title[1],
            "text_tr": f"{text[0]} {own[0]} {basis[0]}", "text_en": f"{text[1]} {own[1]} {basis[1]}",
        })
    return out


# ------------------------------------------------------------ film worlds

# shapes: neighbours, descent, turn, edge, home
# titles: descent, edge, home. lines: start, descent, edge, home when life goes on, home at an end
World = dict[str, Any]
WORLDS: tuple[World, ...] = (
    {"set": "lighthouse", "forms": ("halo", "rain", "shells", "gates", "halo"),
     "titles": (("Yüz basamak", "A hundred steps"), ("Lamba odası", "The lamp room"), ("Karşı kıyı", "The far shore")),
     "lines": (("Kıvılcım bir deniz fenerine varıyor. Bekçi yok, defter açık, son satır yarım.",
                "The Spark reaches a lighthouse. No keeper; the logbook lies open, its last line unfinished."),
               ("Döner merdivende her basamak başka bir yılın sesini veriyor. Kıvılcım en eskisine basarken yavaşlıyor.",
                "On the winding stair each step gives the sound of another year. The Spark slows on the oldest."),
               ("Lamba dönüyor: bir an her yer deniz, bir an hiçbir yer. Kıvılcım ışığın kendisi olduğunu fark ediyor.",
                "The lamp turns: one moment all is sea, the next there is nothing. The Spark finds that it is the light."),
               ("Defterin yarım satırını tamamlayıp iniyor: “Bu gece de herkes geçti.”",
                "It finishes the line in the logbook and climbs down: “Tonight, too, everyone passed.”"),
               ("Lamba sönüyor. Deniz yerinde duruyor; yalnızca onu gören kalmıyor.",
                "The lamp goes out. The sea stays where it is; only the one who saw it is gone."))},
    {"set": "clocks", "forms": ("lattice", "knot", "network", "hourglass", "knot"),
     "titles": (("Dişlilerin arası", "Between the gears"), ("On üçüncü saat", "The thirteenth hour"), ("Tezgâhın üstü", "On the workbench")),
     "lines": (("Kıvılcım bir saatçinin dükkânında. Duvarda bin saat var, hiçbiri aynı şeyi söylemiyor.",
                "The Spark is in a clockmaker's shop. A thousand clocks on the wall, and no two agree."),
               ("Dişlilerin arasından süzülüyor. Biri anneannenin mutfağını, biri ilk okul zilini çeviriyor.",
                "It slips between the gears. One turns a grandmother's kitchen, another the first school bell."),
               ("Bütün yelkovanlar bir an üst üste geliyor. O anın adı yok, yalnızca sesi var.",
                "For an instant all the hands line up. That moment has no name, only a sound."),
               ("Saatler yeniden ayrı düşüyor. Kıvılcım birini kurup cebine koyuyor.",
                "The clocks drift apart again. The Spark winds one and slips it into its pocket."),
               ("Son saat da duruyor. Zaman bitmiyor; artık onu sayan yok.",
                "The last clock stops. Time does not end; there is no one left to count it."))},
    {"set": "library", "forms": ("gates", "helix", "lattice", "network", "helix"),
     "titles": (("Raflar arası", "Between the shelves"), ("Adsız kitap", "The untitled book"), ("Ödünç kartı", "The lending card")),
     "lines": (("Kıvılcım gece açık kalmış bir kütüphaneye giriyor. Kitapların sırtında isim değil, koku var.",
                "The Spark enters a library left open at night. The spines carry scents instead of titles."),
               ("Yağmur kokan rafta bir çocukluk, tütün kokan rafta bir veda. Kıvılcım sayfaları ışığıyla çeviriyor.",
                "A childhood on the shelf that smells of rain, a farewell on the one of tobacco. It turns pages with its glow."),
               ("En dipte adsız bir kitap: her satırı, okunduğu anda yazılıyor.",
                "At the very back lies an untitled book: each line is written as it is read."),
               ("Kitabı yerine koyuyor. Ödünç kartında kendi adını görüyor; iade tarihi boş.",
                "It puts the book back. Its own name is on the lending card; the return date is blank."),
               ("Işıklar kapanıyor. Kitaplar duruyor; onları koklayan biri artık yok.",
                "The lights go off. The books remain; the one who breathed them in does not."))},
    {"set": "train", "forms": ("dunes", "gates", "tunnel", "slit", "dunes"),
     "titles": (("Boş vagonlar", "Empty carriages"), ("İsimsiz istasyon", "The unnamed station"), ("Son durak", "Last stop")),
     "lines": (("Bir gece treni yavaşlamadan geçerken Kıvılcım açık bir kapıdan atlıyor.",
                "A night train passes without slowing, and the Spark leaps in through an open door."),
               ("Her vagon başka bir mevsim. Üçüncüsünde kar yağıyor, yedincisinde biri gülüyor ama görünmüyor.",
                "Each carriage is another season. Snow falls in the third; in the seventh someone laughs, unseen."),
               ("Tren tabelasız bir istasyonda duruyor. Peronda bekleyen, Kıvılcım’ın kendi yansıması.",
                "The train halts at a station with no sign. The figure waiting on the platform is its own reflection."),
               ("Yansıma biletini uzatıyor: dönüş. Pencerede gökyüzü ağarıyor.",
                "The reflection hands over a ticket: return. The sky pales in the window."),
               ("Tren onsuz kalkıyor. Rayların sesi uzun süre duyuluyor, sonra duyulmuyor.",
                "The train leaves without it. The rails can be heard for a long time, and then they cannot."))},
    {"set": "garden", "forms": ("rain", "lotus", "helix", "shells", "lotus"),
     "titles": (("Karın altı", "Beneath the snow"), ("Uyuyan tohum", "The sleeping seed"), ("İlk damla", "The first drop")),
     "lines": (("Kıvılcım kar altındaki bir bahçeye iniyor. Yukarıda beyaz bir sessizlik, aşağıda kalabalık bir bekleyiş.",
                "The Spark sinks into a garden under snow. White silence above, a crowded waiting below."),
               ("Kökler birbirine fısıldıyor. Kıvılcım hangisinin hangisine su verdiğini izliyor.",
                "Roots whisper to one another. The Spark watches which gives water to which."),
               ("Bir tohumun içine giriyor: koca bir ağaç, bir pirinç tanesi kadar karanlıkta katlanmış.",
                "It enters a seed: a whole tree, folded in a darkness the size of a grain of rice."),
               ("Üstte bir damla çözülüyor. Bahçe kimseye haber vermeden başlıyor.",
                "A single drop thaws above. The garden begins without telling anyone."),
               ("Kar kalınlaşıyor. Tohumun ne düşündüğünü hiçbir alet yazmıyor.",
                "The snow deepens. No instrument writes down what the seed was thinking."))},
    {"set": "observatory", "forms": ("spiral", "dunes", "halo", "shells", "spiral"),
     "titles": (("Kumdaki izler", "Tracks in the sand"), ("Eski ışık", "Old light"), ("Şafak nöbeti", "Dawn watch")),
     "lines": (("Çölün ortasında terk edilmiş bir gözlemevi. Kıvılcım kubbenin yarığından içeri süzülüyor.",
                "An abandoned observatory in the desert. The Spark slides in through the slit of the dome."),
               ("Kumun üstünde kendi izlerini görüyor; ama izler ona doğru geliyor.",
                "It sees its own tracks on the sand, but they are walking towards it."),
               ("Mercekte bir yıldız: bin yıl önce sönmüş, ışığı şimdi varıyor. Kıvılcım selam veriyor.",
                "In the lens hangs a star that died a thousand years ago; its light arrives now. The Spark greets it."),
               ("Gün doğarken kubbe kapanıyor. Yıldız gitmiyor, yalnızca gündüzün arkasına geçiyor.",
                "At sunrise the dome closes. The star does not leave; it steps behind the day."),
               ("Bizim ölçtüğümüz ışık burada bitiyor. Yolda olan başka ışık var mı, bu mercek göstermiyor.",
                "The light we could measure ends here. Whether more is on its way, this lens does not show."))},
    {"set": "deepsea", "forms": ("ocean", "helix", "contact", "shells", "ocean"),
     "titles": (("Işığın bittiği derinlik", "Where light runs out"), ("Kendi ışığını yapanlar", "Those who make their own light"), ("Basınç azalıyor", "The pressure eases")),
     "lines": (("Kıvılcım camdan bir kürenin içinde denize bırakılıyor. İlk metrelerde her şey mavi.",
                "The Spark is lowered into the sea in a glass sphere. For the first metres everything is blue."),
               ("Önce kırmızı kayboluyor, sonra sarı, sonra isimler. Geriye nefesin sesi kalıyor.",
                "Red goes first, then yellow, then names. Only the sound of breathing is left."),
               ("Dipte kendi ışığını yapan canlılar var. Kıvılcım ilk kez kalabalıkta kayboluyor ve hoşuna gidiyor.",
                "In the deep live creatures that make their own light. For once the Spark is lost in a crowd, and likes it."),
               ("Küre yükseliyor. Renkler tersten geri geliyor: önce isimler, sonra sarı, en son kırmızı.",
                "The sphere rises. Colours come back in reverse: names, then yellow, and red the last."),
               ("Kablo artık gerilmiyor. Yukarıda biri uzun süre dinliyor.",
                "The cable no longer pulls. Up above, someone listens for a long while."))},
    {"set": "radio", "forms": ("slit", "network", "rain", "slit", "halo"),
     "titles": (("Frekanslar arası", "Between stations"), ("Kendi sesi", "Its own voice"), ("Yayın sürüyor", "Still on air")),
     "lines": (("Kıvılcım bir dağın tepesindeki radyo kulesinde. Kulaklıkta hışırtı, hışırtının içinde bir ülke.",
                "The Spark is in a radio tower on a mountain. Static in the headphones, and a country inside the static."),
               ("Düğmeyi çeviriyor: bir ninni, bir hava durumu, kırk yıl önce söylenmiş bir “alo”.",
                "It turns the dial: a lullaby, a weather report, a hello spoken forty years ago."),
               ("Tam arada, hiçbir istasyonun olmadığı yerde kendi sesini duyuyor. Henüz söylemediği bir cümleyi söylüyor.",
                "Right between stations it hears its own voice, saying a sentence it has not yet spoken."),
               ("Mikrofonu açıyor ve o cümleyi söylüyor. Vadide bir pencerenin ışığı yanıyor.",
                "It opens the microphone and says that sentence. In the valley, a window lights up."),
               ("Yayın kesiliyor. Hışırtı kalıyor; o hışırtı da yavaşça cihazın kendi sesi oluyor.",
                "The broadcast stops. Static remains, and slowly it is only the sound of the device."))},
    {"set": "loom", "forms": ("knot", "lattice", "mobius", "helix", "knot"),
     "titles": (("Çözgü ve atkı", "Warp and weft"), ("Kumaşın arkası", "The back of the cloth"), ("Son düğüm", "The last knot")),
     "lines": (("Karanlık bir odada bir tezgâh çalışıyor. Kıvılcım mekiğin ucuna tutunuyor.",
                "In a dark room a loom is at work. The Spark takes hold of the shuttle."),
               ("Bir ip korku, bir ip merak. Üst üste gelince ikisinden de olmayan bir renk çıkıyor.",
                "One thread is fear, one is curiosity. Crossed, they make a colour that is neither."),
               ("Kumaşın arkasına geçiyor: orada desen yok, yalnızca düğümler var. Hepsi bir şeyi yerinde tutuyor.",
                "It passes to the back of the cloth: no pattern there, only knots, each holding something in place."),
               ("Öne dönünce deseni ilk kez bütün görüyor. Küçük bir hata var; onu sökmüyor.",
                "Back at the front it sees the whole pattern for the first time. There is a small flaw. It leaves it."),
               ("Tezgâh duruyor. İp kesilmiyor, bırakılıyor. Kumaşı artık başkaları taşıyacak.",
                "The loom halts. The thread is not cut but let go. Others will carry the cloth now."))},
    {"set": "theatre", "forms": ("mandala", "mobius", "spiral", "gates", "mandala"),
     "titles": (("Kulis", "Backstage"), ("Seyircisiz sahne", "A stage without an audience"), ("Alkıştan sonra", "After the applause")),
     "lines": (("Kıvılcım boş bir tiyatroya giriyor. Koltukların hepsinde bir ayna oturuyor.",
                "The Spark enters an empty theatre. In every seat sits a mirror."),
               ("Kuliste kostümler asılı: öğrenci, evlat, yabancı, dost. Hepsi üstüne oluyor.",
                "Costumes hang backstage: student, child, stranger, friend. All of them fit."),
               ("Sahneye kostümsüz çıkıyor. Aynalarda bu kez kimse yok, yalnızca ışık var.",
                "It walks on without a costume. This time no one is in the mirrors, only light."),
               ("Bir kostümü yeniden giyip kapıdan çıkıyor. Dışarıda yağmur, gerçek ve soğuk.",
                "It puts one costume back on and leaves. Outside there is rain, real and cold."),
               ("Perde iniyor. Aynalar bir süre daha ışığı tutuyor, sonra bırakıyor.",
                "The curtain falls. The mirrors hold the light a little longer, then let it go."))},
    # Liminal places: lit, empty, on the way to somewhere else.
    {"set": "pool", "forms": ("slit", "ocean", "gates", "shells", "ocean"),
     "titles": (("Fayanslar", "The tiles"), ("Derin uç", "The deep end"), ("Islak ayak izi", "A wet footprint")),
     "lines": (("Kıvılcım kapalı bir yüzme havuzunda. Işıklar açık, su ılık, saat yok. Kimse yok; ama az önce varmış gibi.",
                "The Spark is at an indoor pool. Lights on, water warm, no clock. No one is here, yet it feels as if someone just was."),
               ("Bir oda bitiyor, bir havuz daha başlıyor. Fayanslar hep aynı, yankı her seferinde biraz daha geç.",
                "One room ends and another pool begins. The tiles never change; the echo returns a little later each time."),
               ("Derin ucun dibinde bir kapı var, altından ışık sızıyor. Kıvılcım nefesini tutmadan inebildiğini fark ediyor.",
                "At the bottom of the deep end is a door with light beneath it. The Spark finds it can go down without holding its breath."),
               ("Kapı bir soyunma odasına açılıyor. Aynada buğu; üstünde parmakla yazılmış bir “merhaba”.",
                "The door opens on a changing room. The mirror is fogged, and a finger has written “hello” on it."),
               ("Lambalar sırayla sönüyor, en uzaktan başlayarak. Su, son dalgasını da kenara bırakıyor.",
                "The lamps go out in turn, the farthest first. The water sets its last wave down at the edge."))},
    {"set": "hotel", "forms": ("gates", "lattice", "tunnel", "mobius", "halo"),
     "titles": (("Kat planı", "The floor plan"), ("Numarasız kapı", "The door without a number"), ("Anahtar kartı", "The key card")),
     "lines": (("Bir otelin koridoru. Halının deseni ileri gidiyor, kapılar geri. Uzakta bir buz makinesi çalışıyor.",
                "A hotel corridor. The carpet pattern moves on while the doors move back. Far off, an ice machine hums."),
               ("Her kapının önünde birer çift ayakkabı: çocukluk, okul, ilk iş, düğün. Hepsi onun numarası.",
                "A pair of shoes waits at every door: childhood, school, a first job, a wedding. All in its size."),
               ("Köşeyi dönüyor ve başladığı yere geliyor. Bu kez numarasız bir kapı var, aralık.",
                "It turns the corner and arrives where it began. This time there is a door without a number, ajar."),
               ("Oda toplanmış, pencere sabaha bakıyor. Yastığın üstünde bir not: “Geç çıkış ayarlandı.”",
                "The room is made up and the window faces morning. A note on the pillow: “Late checkout arranged.”"),
               ("Asansör geliyor, kapısı açık bekliyor. Koridor ışıklarını kimse için yakmaya devam ediyor.",
                "The lift comes and waits with its doors open. The corridor keeps its lights on for no one."))},
    {"set": "mall", "forms": ("shells", "network", "spiral", "slit", "rain"),
     "titles": (("Yürüyen merdiven", "The escalator"), ("Kapalı dükkânlar", "Closed shops"), ("Otomatik kapı", "The automatic door")),
     "lines": (("Gece üçte bir alışveriş merkezi. Yürüyen merdiven boş basamak taşıyor, müzik hâlâ çalıyor.",
                "A shopping mall at three in the morning. The escalator carries empty steps and the music still plays."),
               ("Vitrinlerde hatıralar sergileniyor, fiyat etiketleri boş. Kıvılcım birinin camına ışığını yaslıyor.",
                "Memories are on display in the windows, their price tags blank. The Spark leans its glow against the glass."),
               ("Süs havuzunun başında oturuyor. Dipteki her madeni para birinin yarım kalmış dileği.",
                "It sits by the fountain. Every coin at the bottom is someone's unfinished wish."),
               ("Otomatik kapı onu görüp açılıyor. Var olduğunun bu kadar sade bir kanıtını beklemiyordu.",
                "The automatic door sees it and opens. It had not expected such plain proof of being there."),
               ("Müzik parçanın ortasında duruyor. Merdiven bir süre daha dönüyor, alışkanlıktan.",
                "The music stops mid-song. The escalator runs on for a while, out of habit."))},
    {"set": "office", "forms": ("lattice", "gates", "dissolve", "network", "gates"),
     "titles": (("Vızıldayan ışık", "The humming light"), ("Aynı oda, farklı köşe", "The same room, another corner"), ("Çıkış levhası", "The exit sign")),
     "lines": (("Boş, sarı bir oda; ardında bir tane daha. Tavandaki floresan, unutulmuş bir cümle gibi vızıldıyor.",
                "An empty yellow room, and behind it another. The strip light hums like a sentence someone forgot."),
               ("Duvarlar birbirinin aynısı, köşeler değil. Kıvılcım her köşeye küçük bir ışık bırakıyor, dönebilmek için.",
                "The walls are all alike, the corners are not. The Spark leaves a small light in each, to find the way back."),
               ("Bir odada sandalye var, sıcak. Biri burada uzun süre beklemiş ve az önce vazgeçmiş.",
                "In one room there is a chair, still warm. Someone waited here a long time and has only just given up."),
               ("Bıraktığı ışıkları geriye doğru sayıyor. Son köşede bir levha: çıkış. Ok, içeriyi gösteriyor.",
                "It counts its lights backwards. At the last corner hangs a sign: exit. The arrow points inwards."),
               ("Vızıltı kesiliyor. Meğer sessizlik bütün bu zaman onun altındaymış.",
                "The hum stops. It turns out silence was underneath it all along."))},
)

_NEAR: dict[str, tuple[Pair, ...]] = {
    "high": (("el ele tutuşuyor", "are holding hands"), ("aynı cümleyi aynı anda bitiriyor", "finish the same sentence together"),
             ("tek bir kürekle gidiyor", "row with a single oar")),
    "mid": (("arada bir göz göze geliyor", "catch each other's eye now and then"),
            ("birbirinin sözünü yarıda tamamlıyor", "complete half of each other's words"),
            ("aynı şarkıyı iki ayrı odada mırıldanıyor", "hum one tune in two separate rooms")),
    "low": (("herkes kendi şarkısını söylüyor", "each sing their own song"),
            ("aynı apartmanda birbirini tanımadan yaşıyor", "live in one building without having met"),
            ("ayrı pencerelerden aynı yağmura bakıyor", "watch the same rain from different windows")),
}
_WAVE: tuple[Pair, ...] = (
    ("Kıvılcımın altındaki tepeler bu kaydın kendisi.", "The hills beneath the Spark are this very recording."),
    ("Bu sırtlar çizim değil: her biri, bu dosyadaki gerçek bir salınım.", "These ridges are not drawn: each is a real swing from this file."),
    ("Kıvılcım bu beynin el yazısının üstünde yürüyor.", "The Spark is walking across this brain's handwriting."),
    ("Yer kabarıp iniyor; haritayı sinyalin kendisi çizmiş.", "The ground swells and sinks; the signal itself drew this map."),
)
_TITLES: tuple[tuple[Pair, Pair, Pair, Pair], ...] = (
    (("Kıvılcım yola çıkıyor", "The Spark sets out"), ("Bu senin dalgan", "This is your wave"), ("Komşular", "The neighbours"), ("Dönemeç", "The turn")),
    (("İlk adım", "The first step"), ("Dalganın el yazısı", "The handwriting of the wave"), ("İki oda", "Two rooms"), ("Yön değişiyor", "A change of course")),
    (("Kapı aralık", "A door ajar"), ("Ayak altındaki kayıt", "The recording underfoot"), ("Duvarın iki yanı", "Both sides of the wall"), ("Kırılma noktası", "The breaking point")),
    (("Bir ışık uyanıyor", "A light awakens"), ("Sinyalin haritası", "The map of the signal"), ("Karşılıklı pencereler", "Facing windows"), ("Eğim", "The slope")),
)


def near(seed: int, synchrony: float) -> Pair:
    """Say how two regions of this brain get along."""
    level = "high" if synchrony >= 0.65 else "mid" if synchrony >= 0.35 else "low"
    return pick(seed, "near", _NEAR[level])


def wave_line(seed: int) -> Pair:
    """Introduce the chapter that walks over the recording."""
    return pick(seed, "wave", _WAVE)


def plan(scenario: str, context: str | None, seed: int, native: World) -> World:
    """Choose the world of this film; a known context always keeps a world of its own."""
    options = SPECIAL_STORIES[context]["worlds"] if context else (*WORLDS, native)
    world = pick(seed, "world", options)
    lines = world["lines"]
    home = lines[4] if scenario == "terminal" and len(lines) > 4 else lines[3]
    return {"set": world.get("set", "stars"), "forms": world["forms"], "titles": world["titles"], "lines": (*lines[:3], home),
            "common": pick(seed, "titles", _TITLES)}


# Films in which a being appears: 2 = through the whole middle, 1 = at the threshold only.
_VISIONS = {"dmt", "lsd", "ketamine", "lucid"}
_DISTRESS = {"tonic", "focal", "panic", "wound", "burn", "syncope"}


def _being(scenario: str, context: str | None, seed: int) -> list[int]:
    """Choose the being of this film and how long it stays; none in films of distress."""
    if context in _DISTRESS or (context is None and scenario == "epilepsy"):
        return [0, 0]
    return [1 + pick(seed, "being", range(4)), 2 if context in _VISIONS else 1]


def style(scenario: str, context: str | None, seed: int) -> dict[str, Any]:
    """Camera, light and the Spark's path; the page maps these to its own drawing."""
    return {"set": plan(scenario, context, seed, {"forms": (), "titles": (), "lines": [("", "")] * 4})["set"],
            "tint": pick(seed, "tint", range(9)), "path": pick(seed, "path", range(5)),
            "fractal": pick(seed, "fractal", range(6)), "liminal": pick(seed, "liminal", range(5)), "being": _being(scenario, context, seed),
            "sway": pick(seed, "sway", range(4))}


# ----------------------------------------------- situations with a known context

SPECIAL_STORIES: dict[str, dict[str, Any]] = {
    "cardiac": {
        "label": ("Kalp krizi sonucu ölüm", "Death after a heart attack"),
        "headline": ("Kalp durunca: beynin son yarım dakikası", "When the heart stops: the brain's last half minute"),
        "plain": ("Kalp durduktan sonra dalgalar yaklaşık on saniye değişmeden sürer, ardından yavaşlar, küçülür ve düzleşir. Bu yapay örnek, dolaşımı aniden duran hastalarda yayımlanan sırayı taklit eder. Gerçek hayatta her saniye önemlidir: 112 ve hemen kalp masajı.",
                  "After the heart stops the waves go on for about ten seconds, then slow, shrink and flatten. This synthetic example imitates the order published for sudden circulatory arrest. In real life every second counts: call emergency services and start chest compressions."),
        "neuro": ("Enerji deposu olmayan bir organa bakıyorum: kan durunca önce hızlı dalgalar, sonra yavaşlar gidiyor. Çoğu insan çalışmasında EEG otuz saniyeden kısa sürede kaybolur. Düz çizgi geri dönülmezlik demek değildir; zamanında canlandırılan beyin yeniden konuşabilir.",
                  "I am looking at an organ without reserves: when blood stops, fast waves go first and slow ones follow. In most human studies the EEG is gone in under thirty seconds. A flat line does not mean no return; a brain revived in time can speak again."),
        "psyche": ("Kalbi durup döndürülenlerin bir bölümü huzur, ışık ya da bedenine dışarıdan bakma anlatır. Bu anıların hangi saniyede oluştuğu bilinmiyor: düzleşmeden önce mi, dönüş sırasında mı.",
                   "Some people revived after cardiac arrest tell of peace, light or seeing their body from outside. No one knows in which second those memories form: before the line went flat, or on the way back."),
        "soul": ("Kalp, ömür boyu tuttuğu ritmi bir tek kez bırakır. Geride kalanların kulağında o ritim daha uzun süre atar.",
                 "The heart lets go of its lifelong rhythm only once. In the ears of those left behind it beats much longer."),
        "form": "heart", "worlds": (
            {"set": "pulse", "forms": ("heart", "rain", "hourglass", "gates", "dissolve"),
             "titles": (("On saniye", "Ten seconds"), ("Şehrin elektriği", "The city's power"), ("Son lamba", "The last lamp")),
             "lines": (("Bir davul susuyor. Kıvılcım şehrin ortasında başını kaldırıyor: ışıklar henüz yanıyor.",
                        "A drum falls silent. In the middle of the city the Spark looks up: the lights are still on."),
                       ("On saniye boyunca kimse fark etmiyor. Sonra uzak mahalleler kararmaya başlıyor, en hızlı sokaklar önce.",
                        "For ten seconds no one notices. Then the far districts darken, the fastest streets first."),
                       ("Kıvılcım santrale koşuyor. Kapıda bir el, göğse bastırır gibi, ritmi yeniden kurmaya çalışıyor.",
                        "The Spark runs to the power station. At the door a hand, as if pressing a chest, tries to restart the rhythm."),
                       ("Son lamba bir pencerede kalıyor, sonra o da. Şehrin gördüğü son şeyi hiçbir kayıt taşımıyor.",
                        "The last lamp stays in one window, then goes too. No recording carries the last thing the city saw."))},
            {"set": "tide", "forms": ("contact", "heart", "tunnel", "shells", "rain"),
             "titles": (("Çekilen gelgit", "The ebbing tide"), ("Islak kum", "Wet sand"), ("Kıyı çizgisi", "The shoreline")),
             "lines": (("Kıvılcım göğsün içindeki denizin kıyısında. Dalgaları iten o büyük nabız birden duruyor.",
                        "The Spark stands by the sea inside a chest. The great pulse that drove the waves suddenly stops."),
                       ("Deniz bir süre kendi hızıyla sürüyor. Sonra her dalga bir öncekinden biraz daha geride kalıyor.",
                        "The sea runs on for a while by itself. Then each wave falls a little short of the one before."),
                       ("Islak kumda bütün bir ömür kısa kısa parlıyor: bir el, bir kapı, bir temmuz.",
                        "On the wet sand a whole life glints in pieces: a hand, a door, one July."),
                       ("Su bir daha gelmiyor. Kıvılcım kıyıda oturuyor; denizin nereye çekildiğini soran yalnızca o.",
                        "The water does not come back. The Spark sits on the shore, the only one asking where the sea went."))})},
    "tonic": {
        "label": ("Epilepsi nöbeti (tonik-klonik)", "Epileptic seizure (tonic-clonic)"),
        "headline": ("Nöbetin üç perdesi: kilitlenme, sarsılma, sis", "A seizure in three acts: locking, jerking, fog"),
        "plain": ("Önce hızlı ve kasılı bir ritim, ardından gittikçe seyrekleşen büyük vuruşlar, sonunda yavaş bir sis: büyük nöbetin bilinen sırası. Yapay bir örnektir. Birini nöbet geçirirken görürsen yan çevir, başını koru, ağzına bir şey koyma; beş dakikayı aşarsa 112’yi ara.",
                  "First a fast, clenched rhythm, then large beats that grow further apart, and at last a slow fog: the known order of a major seizure. This is synthetic. If you see someone in a seizure, turn them on their side, protect the head, put nothing in the mouth; past five minutes call emergency services."),
        "neuro": ("Vuruşların arası açılıyor: fırtınanın kendi yakıtını tükettiği an bu. Nöbetten sonraki yavaşlama hasar değil, çoğu kez beynin toparlanma biçimidir.",
                  "The gaps between beats widen: this is the storm using up its fuel. The slowing afterwards is mostly how a brain recovers, not damage."),
        "psyche": ("Kişi çoğu zaman bu dakikaları hiç yaşamamış gibi döner. Eksik parçayı başkalarının yüzünden okur; bu yüzden yanındakinin sakinliği ilk ilaçtır.",
                   "People often return as if those minutes never happened. They read the missing part from other faces, so a calm companion is the first medicine."),
        "soul": ("Bazen hafıza bir sayfayı koparıp atar. Kitap yine de o insanın kitabıdır.",
                 "Sometimes memory tears out a page. The book is still that person's book."),
        "form": "burst", "worlds": (
            {"set": "bells", "forms": ("lattice", "burst", "knot", "burst", "network"),
             "titles": (("Bütün çanlar", "All the bells"), ("Aralık açılıyor", "The gaps widen"), ("Sisli meydan", "The square in fog")),
             "lines": (("Kıvılcım çan kuleleriyle dolu bir şehirde. Garip bir koku, tanıdık bir an, sonra tek bir çan.",
                        "The Spark is in a city of bell towers. A strange smell, a familiar moment, then a single bell."),
                       ("Bir anda bütün çanlar aynı ipe bağlanıyor. Ses değil artık bu, bir duvar.",
                        "All at once every bell is tied to one rope. This is no longer sound, it is a wall."),
                       ("Vuruşların arası açılıyor. İki çan arasında Kıvılcım ilk kez kendi adını hatırlıyor.",
                        "The gaps between strokes widen. Between two bells the Spark remembers its own name."),
                       ("Çanlar susuyor, sis iniyor. Biri “buradayım” diyor; şehir o sese doğru yavaşça geri geliyor.",
                        "The bells fall silent and fog comes down. Someone says “I am here”, and the city slowly returns to that voice."))},
            {"set": "sparks", "forms": ("network", "knot", "burst", "mandala", "ocean"),
             "titles": (("Kısa devre", "Short circuit"), ("Tek renk", "A single colour"), ("Yeniden örülen yollar", "Roads rebuilt")),
             "lines": (("Kıvılcım milyonlarca ampulün göz kırptığı bir santralde. Her biri başka bir şey anlatıyor.",
                        "The Spark is in a station of a million blinking bulbs, each telling something different."),
                       ("Bir kablo ötekine değiyor. Ampuller birer birer kendi hikâyesini bırakıp aynı ritme geçiyor.",
                        "One wire touches another. Bulb by bulb they drop their stories and take up one rhythm."),
                       ("Hepsi yandığında hiçbir şey okunmuyor: en parlak an, en az şey söyleyen an.",
                        "With all of them lit nothing can be read: the brightest moment is the one that says least."),
                       ("Sigorta atıyor. Karanlıkta bir ampul, sonra iki. Anlatmaya yarım bir kelimeyle başlıyorlar.",
                        "The fuse blows. In the dark one bulb, then two. They start telling again with half a word."))})},
    "dmt": {
        "label": ("DMT esnasında", "During DMT"),
        "headline": ("DMT sırasında: gözler kapalı, sahne açık", "During DMT: eyes closed, stage open"),
        "plain": ("Alfa ritmi başlangıçta hızla çöküyor, sinyal çeşitleniyor, doruğa yakın yavaş ritimler beliriyor. Yapay örnek, gönüllülerle yapılan kontrollü bir laboratuvar çalışmasının bulgularını taklit eder. Sinyal rüyaya benzediği için kurallar onu öyle adlandırıyor; EEG tek başına maddeyi söyleyemez.",
                  "Alpha collapses fast at onset, the signal grows more diverse, and slow rhythms emerge near the peak. This synthetic example imitates findings from a controlled laboratory study with volunteers. The rules call it a dream because it looks like one; EEG alone cannot name a substance."),
        "neuro": ("Normalde görüntüyü süzen alfa kapısı devrilmiş. İçeriden gelen sahne, dışarıdan gelmiş gibi işleniyor. Uyanık bir beyinde rüya benzeri yavaş ritimlerin belirmesi beni en çok burada durduruyor.",
                  "The alpha gate that filters images has fallen. A scene from inside is processed as if it came from outside. Dream-like slow rhythms in a waking brain are what stop me here."),
        "psyche": ("Katılımcılar “başka bir yere vardım” der, bazıları karşılaştığı varlıkları anlatır. Yaşantının gücü gerçektir; gösterdiği yerin gerçek olduğu anlamına gelmez. Yatkın kişilerde ağır kaygı ve psikoz riski de vardır.",
                   "Participants say they arrived somewhere else, and some describe beings they met. The force of the experience is real; that does not make the place real. For vulnerable people there is also a risk of severe anxiety and psychosis."),
        "soul": ("Ölüme yakın anlatılarla benzerliği çarpıcıdır: ışık, geçit, karşılanma. Belki de ortak olan öte dünya değil, sınırda duran insan beynidir.",
                 "The likeness to near-death accounts is striking: light, passage, being welcomed. Perhaps what they share is not another world but a human brain at its edge."),
        "form": "mandala", "worlds": (
            {"set": "kaleido", "forms": ("mandala", "knot", "helix", "mandala", "spiral"),
             "titles": (("Duvar kâğıdı soyuluyor", "The wallpaper peels"), ("Çok yüzlü salon", "The many-sided hall"), ("Cümlesiz dönüş", "Back without a sentence")),
             "lines": (("Kıvılcım gözlerini kapatıyor ve oda gözlerini açıyor.",
                        "The Spark closes its eyes, and the room opens its own."),
                       ("Duvar kâğıdındaki desen soyuluyor, altından başka bir desen, onun altından bir makine çıkıyor. Hepsi ona bakıyor.",
                        "The pattern on the wall peels away; beneath it another pattern, beneath that a machine. All of it looks back."),
                       ("Sayısız yüzü olan bir salonda duruyor. Her yüz aynı anda aynı şeyi anlatıyor, ama kelimesiz.",
                        "It stands in a hall with countless faces. Each face explains the same thing at once, without words."),
                       ("Desenler kapanıyor. Kıvılcım elinde bir cevapla dönüyor; soruyu ise orada unutmuş.",
                        "The patterns fold shut. The Spark comes back holding an answer; it left the question there."))},
            {"set": "onion", "forms": ("shells", "gates", "mandala", "knot", "halo"),
             "titles": (("Kabuk kabuk", "Shell by shell"), ("Karşılayanlar", "Those who greet"), ("Yeniden bir beden", "A body again")),
             "lines": (("Bir zil sesi yükseliyor, inceliyor, ışığa dönüşüyor. Kıvılcım artık odada değil.",
                        "A ringing rises, thins and turns to light. The Spark is no longer in the room."),
                       ("Geometri soğan gibi açılıyor. Her katmanda biraz daha az “ben”, biraz daha çok renk var.",
                        "Geometry opens like an onion. In each layer there is a little less self and a little more colour."),
                       ("Eşikte bekleyenler gülümsüyor. Kıvılcım onları tanıdığını sanıyor; belki de kendi zihninin elçileri.",
                        "Those waiting at the threshold smile. The Spark thinks it knows them; perhaps they are envoys of its own mind."),
                       ("Ağırlık geri geliyor: önce eller, sonra saat, sonra adı. On dakika bile geçmemiş.",
                        "Weight returns: hands first, then the clock, then a name. Not even ten minutes have passed."))})},
    "touch": {
        "label": ("Tensel temas esnasında", "During gentle touch"),
        "headline": ("Temas anı: deri konuşuyor, ritim geri çekiliyor", "A moment of touch: skin speaks, rhythm steps back"),
        "plain": ("Dinlenme ritmi, deriye her dokunuşta geri çekiliyor ve dokunuş bitince dönüyor. Yavaş ve nazik okşamada alfa ve beta dalgalarının azaldığını bildiren çalışmaları taklit eden yapay bir örnektir. EEG kimin dokunduğunu ya da ne hissedildiğini göstermez.",
                  "The resting rhythm steps back with every stroke of the skin and returns when it ends. This synthetic example imitates studies reporting fewer alpha and beta waves during slow, gentle stroking. EEG shows neither who is touching nor what is felt."),
        "neuro": ("Tüylü deride yavaş okşamaya en iyi yanıt veren ince sinir lifleri vardır; haberi acele etmeden taşırlar. Benim gördüğüm ise kabuğun kulak kesilmesi: ritim, bir şey geldiğinde susar.",
                  "Hairy skin holds thin nerve fibres that answer best to slow stroking, and they carry the news unhurried. What I see is the cortex listening: the rhythm hushes when something arrives."),
        "psyche": ("İstenen bir dokunuş, “yalnız değilsin” cümlesinin sözsüz halidir. Aynı hareket istenmediğinde bambaşka bir şeydir; anlamı deri değil, güven belirler.",
                   "Wanted touch is the wordless form of “you are not alone”. The same movement unwanted is something else entirely; trust sets the meaning, not the skin."),
        "soul": ("İlk dilimiz dokunmaktı, çoğu zaman son dilimiz de o olur: hastane yatağında tutulan bir el.",
                 "Touch was our first language and is often our last: a hand held beside a hospital bed."),
        "form": "contact", "worlds": (
            {"set": "skin", "forms": ("contact", "ocean", "helix", "contact", "lotus"),
             "titles": (("Yavaş haberciler", "Slow messengers"), ("İki kıyı", "Two shores"), ("Kalan sıcaklık", "The warmth that stays")),
             "lines": (("Kıvılcım derinin altında, karanlık bir ovada. Yukarıdan ağır ağır bir hava değişimi geliyor.",
                        "The Spark lies on a dark plain beneath the skin. A slow change of weather is coming from above."),
                       ("Haberciler koşmuyor, yürüyor. Taşıdıkları şey bilgi değil, bir ton.",
                        "The messengers do not run, they walk. What they carry is a tone, not a fact."),
                       ("İki kıyı birbirine değiyor. Bir an hangisinin dokunan, hangisinin dokunulan olduğu bilinmiyor.",
                        "Two shores meet. For a moment no one can say which is touching and which is touched."),
                       ("El çekiliyor. Kıvılcım sıcaklığın elden daha uzun kaldığını fark ediyor.",
                        "The hand withdraws. The Spark notices that the warmth stays longer than the hand."))},
            {"set": "ripples", "forms": ("halo", "contact", "lotus", "helix", "contact"),
             "titles": (("Omuz haritası", "The map of a shoulder"), ("Kelimesiz cümle", "A sentence without words"), ("Ritim dönüyor", "The rhythm returns")),
             "lines": (("Kıvılcım gözleri kapalı birinin içinde, sakin bir uğultuda oturuyor.",
                        "The Spark sits inside someone with closed eyes, in a quiet hum."),
                       ("Bir omuzda bir yol çiziliyor. Uğultu susuyor; bütün ev kapıya dönüyor.",
                        "A path is drawn across a shoulder. The hum stops; the whole house turns to the door."),
                       ("Söylenen şeyin harfi yok ama noktalaması var: burada dur, burada devam et, burada korkma.",
                        "What is said has no letters, only punctuation: stop here, go on here, do not be afraid here."),
                       ("Uğultu geri geliyor, ama aynı değil. İçinde artık iki kişi var.",
                        "The hum comes back, but not the same. There are two people in it now."))})},
    "lucid": {
        "label": ("Lüsid rüya", "Lucid dream"),
        "headline": ("Lüsid rüya: rüyada olduğunu bilen beyin", "Lucid dream: a brain that knows it dreams"),
        "plain": ("Zemin rüyalı uykuya benziyor; üstünde kısa, hızlı uyanışlar var. Yapay örnek, rüyada olduğunu fark eden kişilerde bildirilen hızlı dalga artışını taklit eder. Bu bulgu tartışmalıdır; göz hareketleri de benzer iz bırakabilir.",
                  "The ground resembles dreaming sleep, with brief fast awakenings on top. This synthetic example imitates the rise of fast waves reported when people realise they are dreaming. The finding is debated; eye movements can leave a similar trace."),
        "neuro": ("Uykunun içinde ön bölgeden kısa yoklamalar geliyor. Laboratuvarda lüsid rüya görenler, önceden kararlaştırılmış göz hareketleriyle dışarıya işaret verebilmiştir.",
                  "Brief check-ins from the front arrive within sleep. In the laboratory, lucid dreamers have signalled to the outside with eye movements agreed beforehand."),
        "psyche": ("Kâbus gören biri “bu bir rüya” diyebildiğinde korku aynı korku olmaktan çıkar. Uyanmadan uyanmak, denetim kadar bırakmayı da öğretir.",
                   "When a person in a nightmare can say “this is a dream”, the fear changes. Waking without waking teaches letting go as much as control."),
        "soul": ("Belki de sorulacak soru şu: bunun bir rüya olduğunu bilmeden kaç gün geçirdik?",
                 "Perhaps the question is how many days we have spent without asking whether this is a dream."),
        "form": "mobius", "worlds": (
            {"set": "sixfingers", "forms": ("dunes", "mobius", "gates", "slit", "mobius"),
             "titles": (("Yanlış sayıda parmak", "The wrong number of fingers"), ("Rüyanın mimarı", "The architect of the dream"), ("Seçilen uyanış", "A chosen waking")),
             "lines": (("Kıvılcım tanıdık bir sokakta yürüyor. Tabelalar her bakışta başka bir şey yazıyor.",
                        "The Spark walks a familiar street. The signs read differently at every glance."),
                       ("Ellerine bakıyor: altı parmak. Gülümsüyor. “Demek buradayım,” diyor.",
                        "It looks at its hands: six fingers. It smiles. “So this is where I am,” it says."),
                       ("Gökyüzünü bir perde gibi katlıyor, altından deniz çıkıyor. Yerçekimi izin istiyor.",
                        "It folds the sky like a curtain and finds the sea beneath. Gravity asks for permission."),
                       ("Uyanmayı kendi seçiyor. Son bir kez uçup yatağın içine, nefesin ortasına iniyor.",
                        "It chooses to wake. One last flight, then down into the bed, into the middle of a breath."))},
            {"set": "shadow", "forms": ("mobius", "spiral", "contact", "knot", "dunes"),
             "titles": (("Bilen ve yürüyen", "The one who knows, the one who walks"), ("Kâbusun adı", "The name of the nightmare"), ("Aralık göz", "One eye open")),
             "lines": (("Rüyanın içinde iki Kıvılcım var: biri yürüyor, öteki yürüdüğünü biliyor.",
                        "There are two Sparks in the dream: one walks, the other knows that it walks."),
                       ("Merdivenden bir gölge iniyor. Yürüyen kaçmak istiyor, bilen durup bekliyor.",
                        "A shadow comes down the stairs. The walker wants to run; the knower stays and waits."),
                       ("“Sen kimsin?” diye soruyor. Gölge şaşırıyor; ona bunu daha önce kimse sormamış.",
                        "“Who are you?” it asks. The shadow is startled; no one has ever asked."),
                       ("İki Kıvılcım tek bir göz kapağında buluşuyor. Sabah, rüyanın devamı gibi başlıyor.",
                        "The two Sparks meet at one eyelid. Morning begins like the rest of the dream."))})},
    "syncope": {
        "label": ("Bayılma ve geri dönüş", "Fainting and coming back"),
        "headline": ("Bayılma: yavaş, düz, yavaş ve yeniden uyanık", "Fainting: slow, flat, slow and awake again"),
        "plain": ("Dalgalar yavaşlıyor, kısa bir süre düzleşiyor ve geri geliyor. Beyne giden kan kısa süre azaldığında görülen “yavaş-düz-yavaş” sırasını taklit eden yapay bir örnektir. Sönen beyinden farkı tek kelimedir: dönüş. İlk kez, eforla ya da göğüs ağrısıyla bayılan biri hekime görünmelidir.",
                  "The waves slow, go flat for a while and return. This synthetic example imitates the slow-flat-slow order seen when blood flow to the brain briefly drops. One word separates it from a fading brain: return. Anyone who faints for the first time, on exertion or with chest pain should see a physician."),
        "neuro": ("Ortadaki sessizlik ölümdekiyle neredeyse aynı görünür. Farkı ancak devamı söyler; bu yüzden bir EEG’nin yalnızca bir anına bakıp hüküm vermem.",
                  "The silence in the middle looks almost the same as in death. Only what follows tells them apart, so I never judge an EEG from one instant."),
        "psyche": ("Bayılanlar sesin uzaklaştığını, görüşün daraldığını, bazen de kısa ve yoğun bir rüyayı anlatır. Laboratuvarda bayıltılan gönüllülerden bile ölüme yakın yaşantıyı andıran anlatılar gelmiştir.",
                   "People who faint tell of sound moving away, sight narrowing and sometimes a short, dense dream. Even volunteers made to faint in a laboratory have given accounts that recall near-death experiences."),
        "soul": ("Küçük bir ölüm provası, ama perdesi yeniden açılan türden. Yere düşen beden, dönüş yolunu kendi buluyor.",
                 "A small rehearsal of dying, but one whose curtain rises again. The fallen body finds the way back by itself."),
        "form": "hourglass", "worlds": (
            {"set": "iris", "forms": ("halo", "hourglass", "shells", "tunnel", "halo"),
             "titles": (("Kenarlar kararıyor", "The edges darken"), ("Sıfırıncı saniye", "Second zero"), ("Tavandaki lamba", "The lamp on the ceiling")),
             "lines": (("Kalabalık bir odada sesler birden suyun altına iniyor. Kıvılcım duvara tutunuyor.",
                        "In a crowded room the voices suddenly sink under water. The Spark leans on the wall."),
                       ("Resmin kenarları kararıyor, ortada bozuk para kadar bir ışık kalıyor.",
                        "The edges of the picture darken until only a coin of light is left."),
                       ("Hiçbir şey. Ne ses, ne süre. Kıvılcım bile kendini bir an yok yazıyor.",
                        "Nothing. No sound, no duration. For a moment even the Spark marks itself absent."),
                       ("Sonra tavanda bir lamba, üstünde yüzler. “Ne kadar oldu?” diye soruyor. “Birkaç saniye,” diyorlar. Ona göre bir ömür.",
                        "Then a lamp on a ceiling, and faces. “How long?” it asks. “A few seconds.” To the Spark, a lifetime."))},
            {"set": "lift", "forms": ("contact", "rain", "hourglass", "shells", "lotus"),
             "titles": (("Asansör iniyor", "The lift goes down"), ("Düğmesiz kat", "The floor without a button"), ("Yeniden zemin", "Ground again")),
             "lines": (("Kıvılcım bir asansörde. Kat göstergesi geri saymaya başlıyor, düğmeye basan yok.",
                        "The Spark is in a lift. The floor display starts counting down, though no one pressed a button."),
                       ("Her katta bir ses kapanıyor: önce konuşmalar, sonra ayak sesleri, en son kendi adı.",
                        "At each floor a sound shuts off: talk, then footsteps, and its own name last."),
                       ("Asansör listede olmayan bir katta duruyor. Kapı açılıyor; dışarıda yalnızca bekleyiş var.",
                        "The lift stops at a floor that is not on the list. The door opens; outside there is only waiting."),
                       ("Halat geriliyor, kabin yükseliyor. Adı geri geldiğinde yüzü serin bir zemine değiyor.",
                        "The cable tightens and the lift climbs. When its name returns, its cheek is on a cool floor."))})},
}

SPECIAL_STORIES.update(MORE)


def expert_for(context: str) -> dict[str, str]:
    """Return headline, plain text and the three voices for a known situation."""
    v = SPECIAL_STORIES[context]
    return {f"{field}_{lang}": v[field][n] for n, lang in enumerate(("tr", "en"))
            for field in ("headline", "plain", "neuro", "psyche", "soul")}
