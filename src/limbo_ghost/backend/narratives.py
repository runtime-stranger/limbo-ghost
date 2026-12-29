"""Expert-style narration for each recognised EEG scenario (Turkish + English).

Three voices read every recording: a neurologist (what the signal does), a
psychiatrist of consciousness and the unconscious (what such a state is like),
and a contemplative voice (what people have made of it). The voices are a
narrative device of this software, not statements by a real clinician.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

from limbo_ghost.backend import journeys, portrait

# headline: one plain sentence. plain: explanation for a complete newcomer.
# reading: name of the 10-item interpretation list for this scenario.
VOICES: dict[str, dict[str, dict[str, str]]] = {
    "terminal": {
        "tr": {
            "headline": "Afterlife analizi: sönen bir beynin son izi",
            "plain": "Beynin elektriği bu kayıtta giderek azalıyor ya da neredeyse hiç görünmüyor. Bu tablo ölüme yakın süreçlerde görülür; derin anestezi, aşırı soğuma ve gevşemiş bir elektrot da aynı izi bırakabilir.",
            "neuro": "Burada beni durduran şey gerilimin çekilmesidir; sönen bir beyinde çoğu kez önce ritim yavaşlar, ardından dalga küçülür. Oksijensiz kalan korteks kendini korumak için susar; bazı kayıtlarda bu suskunluktan hemen önce kısa bir gama yükselişi bildirilmiştir. Çizginin düzleşmesi, saçlı deriden ölçebildiğimiz etkinliğin bittiğini söyler; daha derinde ne olduğunu söylemez.",
            "psyche": "Bu eşikten dönebilen insanların bir bölümü berraklık, huzur ve hayatının gözünün önünden geçmesini anlatır. Bu anlatılar gerçektir ve ciddiye alınmalıdır. Yine de bir EEG çizgisi, o anda ne yaşandığını tek başına gösteremez.",
            "soul": "İnsanlık bu geçide tünel, ırmak, kapı ve ışık dedi. Ben çizginin sustuğu yerde bilginin de sustuğunu görürüm. Orada bir devam olup olmadığı ölçümün değil, inancın ve anlamın sorusudur; bu soruya saygıyla eğilirim.",
        },
        "en": {
            "headline": "Afterlife analysis: the last trace of a fading brain",
            "plain": "The brain's electricity fades in this recording or is almost absent. This picture is seen near death; deep anaesthesia, severe cooling and a loose electrode can leave the same trace.",
            "neuro": "What stops me here is the voltage withdrawing; in a fading brain the rhythm often slows first and then the waves shrink. A cortex starved of oxygen falls silent to protect itself; in some recordings a brief gamma rise has been reported just before that silence. A flat line tells us that activity measurable at the scalp has ended. It does not tell us what happens deeper.",
            "psyche": "Some people who return from this threshold describe clarity, peace and their life passing before them. Those accounts are real and deserve to be taken seriously. Still, an EEG line alone cannot show what was lived in that moment.",
            "soul": "Humanity has called this passage a tunnel, a river, a gate, a light. Where the line falls silent, I see our knowledge fall silent too. Whether anything continues is a question of faith and meaning, not of measurement, and I bow to it with respect.",
        },
        "reading": {"tr": "Afterlife okuması", "en": "Afterlife reading"},
    },
    "dream": {
        "tr": {
            "headline": "Rüya analizi: beden uykuda, zihin sahnede",
            "plain": "Dalgalar küçük, hızlı ve karışık; derin uykunun büyük dalgaları yok. Bu tablo rüyaların en canlı olduğu REM uykusuna benzer. Kesin ayrım için göz ve kas kaydı da gerekir.",
            "neuro": "Teta ritmi öne çıkmış, alfa geri çekilmiş, gerilim düşük. REM uykusunda korteks neredeyse uyanık gibi çalışır, beyin sapı ise bedeni hareketsiz tutar. Yalnız EEG ile bakınca uykuya dalış evresi de buna çok benzeyebilir.",
            "psyche": "Rüyada duygu merkezleri canlı, denetleyen akıl gevşektir; bu yüzden en tuhaf sahne bile o an doğal gelir. Bilinçaltı burada günün artıklarını, eski korkuları ve özlemleri yan yana dizer. EEG rüyanın görülüyor olabileceğini söyler, konusunu söylemez.",
            "soul": "Rüya, her gece prova ettiğimiz küçük bir ayrılıştır: dünya kapanır, bir başka dünya açılır, sabah geri döneriz. Eski bilgeler uykuyu ölümün kardeşi saymıştı; ama bu kayıttaki kardeş, geri dönmeyi bilen olandır.",
        },
        "en": {
            "headline": "Dream analysis: the body sleeps, the mind takes the stage",
            "plain": "The waves are small, quick and mixed, without the large waves of deep sleep. This resembles REM sleep, when dreams are most vivid. Telling it apart for certain also needs eye and muscle recordings.",
            "neuro": "Theta comes forward, alpha steps back, voltage is low. In REM sleep the cortex works almost as if awake while the brainstem keeps the body still. Seen through EEG alone, the drift into sleep can look very similar.",
            "psyche": "In dreams the emotional centres are lively and the supervising mind is loose, so even the strangest scene feels natural. Here the unconscious lays the day's remains beside old fears and longings. EEG can say that dreaming is plausible; it cannot say what the dream is about.",
            "soul": "A dream is a small departure we rehearse each night: one world closes, another opens, and in the morning we return. The ancients called sleep the brother of death. The brother in this recording is the one who knows the way back.",
        },
        "reading": {"tr": "Rüya okuması", "en": "Dream reading"},
    },
    "sleep": {
        "tr": {
            "headline": "Uyku analizi: beynin gece denizi",
            "plain": "Büyük ve yavaş dalgalar baskın. Bu, bedenin onarıldığı ve anıların yerleştiği rüyasız uykuya benzer; dalgalar büyüdükçe uyku derinleşir. Sağlıklı uykunun beklenen parçasıdır.",
            "neuro": "Milyonlarca nöron birlikte susup birlikte ateşliyor; saçlı deride büyük delta dalgaları olarak görünür. Araya giren kısa iğcikler, talamusun dış dünyaya kapıyı kapattığını düşündürür.",
            "psyche": "Bu evrede benlik duygusu en silik halindedir. Uyandırılan kişi çoğunlukla ya hiçbir şey hatırlamaz ya da tek bir düşünce kırıntısı anlatır. Bilinçaltı burada sahne kurmaz, arşiv düzenler.",
            "soul": "Hiçbir şey olmuyor gibi görünen yerde en derin onarım yapılır. Bu sessizlik bir son değil, dinlenmedir: dalga çekilir ve yeniden gelir.",
        },
        "en": {
            "headline": "Sleep analysis: the brain's night sea",
            "plain": "Large, slow waves dominate. This resembles dreamless sleep, when the body repairs itself and memories settle; the larger the waves, the deeper the sleep. It is an expected part of healthy sleep.",
            "neuro": "Millions of neurons fall silent together and fire together, which appears at the scalp as large delta waves. The short spindles in between suggest the thalamus closing the door on the outside world.",
            "psyche": "The sense of self is at its faintest here. People woken from this stage usually remember nothing, or a single scrap of thought. The unconscious is not staging scenes; it is sorting the archive.",
            "soul": "The deepest repair happens where nothing seems to happen. This silence is rest, not an ending: the wave withdraws and comes again.",
        },
        "reading": {"tr": "Uyku okuması", "en": "Sleep reading"},
    },
    "epilepsy": {
        "tr": {
            "headline": "Nöbet benzeri analiz: beyinde eşzamanlı fırtına",
            "plain": "Kaydın bir bölümünde çok güçlü ve tekdüze bir ritim var. Nöbetlerde böyle görünebilir; çiğneme, titreme ya da kablo hareketi de benzer iz bırakabilir. Gerçek bir kişinin kaydıysa bir nöroloğa gösterin.",
            "neuro": "Normalde ayrı ayrı konuşan bölgeler tek bir ritme kilitlenmiş. Yüksek gerilimli ve düzenli deşarj, uyarılma ile frenleme dengesinin bozulduğunu düşündürür. Tanı; öykü, video ve uzman okuması ister.",
            "psyche": "Nöbet sırasında kişi donakalabilir, bir koku ya da 'bunu yaşamıştım' duygusu hissedebilir, sonrasını hiç hatırlamayabilir. Bu bir irade zayıflığı değil, elektriksel bir kesintidir. Damgalamadan, sakince karşılanmalıdır.",
            "soul": "Eski çağlar bu fırtınaya kutsal hastalık derdi. Bugün adını ve tedavisini biliyoruz. Fırtına diner; geriye kalan insanın kendisidir.",
        },
        "en": {
            "headline": "Seizure-like analysis: a synchronous storm",
            "plain": "Part of the recording holds a very strong, uniform rhythm. Seizures can look like this; chewing, tremor or a moving cable can too. If this belongs to a real person, show it to a neurologist.",
            "neuro": "Regions that normally speak separately have locked into one rhythm. A regular high-voltage discharge suggests that excitation has escaped its brakes. A diagnosis needs history, video and an expert reading.",
            "psyche": "During a seizure a person may freeze, sense a smell or a feeling of having lived this before, and remember nothing afterwards. This is an electrical interruption, not weakness of will. It should be met calmly, without stigma.",
            "soul": "Antiquity called this storm the sacred disease. Today we know its name and its treatments. The storm passes; the person remains.",
        },
        "reading": {"tr": "Nöbet deneyimi okuması", "en": "Seizure experience reading"},
    },
    "anesthesia": {
        "tr": {
            "headline": "Anestezi / koma benzeri analiz: ışıkları kısılmış bir ev",
            "plain": "Beyin etkinliği baskılanmış görünüyor: ya patlama ve sessizlik sırayla geliyor ya da yavaş dalgaların üstünde alfa ritmi duruyor. Anestezide beklenir; ilaçsız bir hastada görülürse acil uzman değerlendirmesi ister.",
            "neuro": "Etkinlik baskılı, ama kaybolmuyor. Sönen bir beyinden farkı budur: ritim sürüyor ya da her sessizlikten sonra geri geliyor. Bu görünüm derin anestezide, yoğun sedasyonda ve bazı komalarda ortaya çıkar.",
            "psyche": "Anestezi uyku değildir; zamanın dikişi sökülür. İnsan çoğunlukla 'gözümü kapadım, açtım' der. Küçük bir grup sonradan rüya benzeri parçalar anlatır, bu yüzden hastanın yanında saygıyla konuşulur.",
            "soul": "Ev karanlık, ama kapısı kilitli değil. Burada bilinç yok olmuş olmaktan çok askıya alınmış gibidir; hekimin işi, dönüş yolunu açık tutmaktır.",
        },
        "en": {
            "headline": "Anaesthesia / coma-like analysis: a house with its lights turned down",
            "plain": "Brain activity looks suppressed: either bursts alternate with silence, or alpha rides on slow waves. This is expected under anaesthesia. In a patient without such drugs it needs urgent expert review.",
            "neuro": "Activity is suppressed but not lost. That is the difference from a fading brain: the rhythm persists, or returns after each silence. This appears in deep anaesthesia, heavy sedation and some comas.",
            "psyche": "Anaesthesia is not sleep; the seam of time comes undone. Most people say they closed their eyes and opened them. A small group later describes dream-like fragments, which is why we speak respectfully beside a patient.",
            "soul": "The house is dark, but its door is not locked. Consciousness here seems suspended more than gone, and the physician's work is to keep the way back open.",
        },
        "reading": {"tr": "Askıdaki bilinç okuması", "en": "Suspended consciousness reading"},
    },
    "meditation": {
        "tr": {
            "headline": "Meditasyon benzeri analiz: uyanık bir durgunluk",
            "plain": "Alfa ve teta ritimleri birlikte ve düzenli. Derin gevşemede ve meditasyonda görülebilir. Gözleri kapalı dinlenen biri de buna çok benzer bir iz bırakır.",
            "neuro": "Alfa, gereksiz girdiyi süzen bir bekçi gibidir; teta içe dönük dikkatle birlikte artar. İkisinin aynı anda ve bölgeler arası uyumla görülmesi, uykuya kaymadan gevşeyen bir beyni düşündürür.",
            "psyche": "Düşünceler gelir, ama tutulmaz. İçerideki eleştirmenin sesi kısılır, beden sınırları yumuşar. Bilinçaltı bastırılmadan izlenebildiğinde, gücünü kaybetmeden yumuşar.",
            "soul": "Gölün yüzeyi durulunca dibi görünür. Pek çok gelenek bu hali, ölmeden önce ölmeyi öğrenmek diye anlatır: bırakmayı, korkmadan.",
        },
        "en": {
            "headline": "Meditation-like analysis: a wakeful stillness",
            "plain": "Alpha and theta rhythms appear together and steadily. This can be seen in deep relaxation and meditation. Someone simply resting with closed eyes leaves a very similar trace.",
            "neuro": "Alpha acts like a gatekeeper filtering needless input; theta rises with inward attention. Seeing both together, in step across regions, suggests a brain that relaxes without slipping into sleep.",
            "psyche": "Thoughts arrive but are not held. The inner critic grows quiet and the body's edges soften. When the unconscious can be watched without being pushed down, it softens without losing its strength.",
            "soul": "When the lake is still, its floor appears. Many traditions describe this as learning to die before dying: to let go, without fear.",
        },
        "reading": {"tr": "İçe bakış okuması", "en": "Inward reading"},
    },
    "normal": {
        "tr": {
            "headline": "Uyanık beyin analizi: evin ışıkları yanıyor",
            "plain": "Ritimler uyanık ve sakin bir beyne benziyor. Ölüm, rüya ya da nöbet örüntüsü öne çıkmıyor. Bu iyi bir karşılaştırma kaydıdır; yine de her şeyin yolunda olduğunu kanıtlamaz.",
            "neuro": "Alfa ritmi ve hızlı dalgalar dengeli duruyor. Gözler kapanınca alfa güçlenir, açılınca çekilir; beynin rölantisi gibidir. Belirgin bir yavaşlama ya da baskılanma ölçülmüyor.",
            "psyche": "Dikkat dışarıda, benlik yerli yerinde. Bilinçaltı yine çalışır: seçimlerimizin, alışkanlıklarımızın ve ani kaygılarımızın altından sessizce akar. Uyanıklık, buzdağının yalnızca güneş alan yüzüdür.",
            "soul": "Sonsuzluğu hep uzakta ararız; oysa en büyük gizem şu anda bu satırları okuyan farkındalıktır. Bu kayıt bir eşik değil, bir evdir.",
        },
        "en": {
            "headline": "Awake brain analysis: the lights are on",
            "plain": "The rhythms resemble an awake, calm brain. No death, dream or seizure pattern stands out. It makes a good comparison recording, though it does not prove that all is well.",
            "neuro": "Alpha and faster waves sit in balance. Alpha strengthens when the eyes close and retreats when they open, like an engine idling. No marked slowing or suppression is measured.",
            "psyche": "Attention faces outward and the self is in its place. The unconscious still works, flowing quietly beneath our choices, habits and sudden worries. Wakefulness is only the sunlit face of the iceberg.",
            "soul": "We look for eternity far away, yet the greatest mystery is the awareness reading these lines now. This recording is a home, not a threshold.",
        },
        "reading": {"tr": "Uyanık bilinç okuması", "en": "Waking consciousness reading"},
    },
    "other": {
        "tr": {
            "headline": "Kararsız kayıt: iz tek bir hale oturmuyor",
            "plain": "Sinyal hiçbir örüntüye yeterince benzemiyor. Kayıt kısa, gürültülü ya da karma olabilir. Ne kaydı olduğunu biliyorsan türünü elle seçebilirsin.",
            "neuro": "Emin olmadığım yerde emin görünmem. Bantlar arasında belirgin bir baskınlık yok; daha uzun ve temiz bir kayıt, elektrot bilgisi ve kaydın bağlamı gerekir.",
            "psyche": "Belirsizlik de bir bulgudur. Zihin çoğu zaman iki hal arasında dolaşır: uykuya dalarken, uyanırken, dalıp giderken.",
            "soul": "Limbo tam olarak budur: ne burası ne orası. Acele bir ad koymaktansa eşiğin kendisine bakalım.",
        },
        "en": {
            "headline": "Undecided recording: the trace fits no single state",
            "plain": "The signal does not resemble any pattern closely enough. It may be short, noisy or mixed. If you know what was recorded, you can choose the type yourself.",
            "neuro": "Where I am unsure, I do not pretend otherwise. No band clearly dominates; a longer, cleaner recording, electrode details and context are needed.",
            "psyche": "Uncertainty is also a finding. The mind often wanders between two states: falling asleep, waking, drifting off.",
            "soul": "This is exactly what limbo means: neither here nor there. Rather than rush to a name, let us look at the threshold itself.",
        },
        "reading": {"tr": "Eşik okuması", "en": "Threshold reading"},
    },
}

# Readings 4, 8 and 10 speak about dying in the generic list. For every other
# scenario they are replaced with something that fits the recording.
_READING_SWAPS: dict[str, dict[int, tuple[str, str, str, str]]] = {
    "dream": {
        4: ("Anıların rüyaya karışması", "Memories woven into the dream",
            "REM uykusunda yeni anılar eskilerle birleşir. Rüyadaki tanıdık yüzler bundan olabilir.",
            "In REM sleep new memories merge with old ones, which may be why faces feel familiar."),
        8: ("Uyanıklığa yakınlık", "Closeness to waking",
            "REM, uyanıklığa en çok benzeyen uyku evresidir; uyandırılan kişi rüyasını çoğu kez anlatabilir.",
            "REM is the sleep stage most like waking; a person woken here can often retell the dream."),
        10: ("Genel rüya olasılığı yorumu", "Overall dream view",
             "Skor, sinyalin canlı bir iç sahneyle ne kadar bağdaştığını özetler. Rüyanın içeriğini göstermez.",
             "The score sums up how well the signal fits a vivid inner scene. It does not reveal the dream's content."),
    },
    "sleep": {
        4: ("Anıların yerleşmesi", "Memories settling",
            "Yavaş dalgalar ve iğcikler, günün anılarının kalıcı hale gelmesiyle ilişkilendirilir.",
            "Slow waves and spindles are linked with the day's memories becoming lasting."),
        8: ("Rüya evresine geçiş", "Passage towards dreaming",
            "Derin uykuyu çoğu gece REM izler; bu kayıt o yolculuğun dip noktasına benziyor.",
            "On most nights REM follows deep sleep; this recording resembles the lowest point of that journey."),
        10: ("Genel derin uyku yorumu", "Overall deep sleep view",
             "Skor, dinlenen ama bütünlüğünü koruyan bir beyne benzerliği özetler.",
             "The score sums up the resemblance to a brain at rest that keeps its integrity."),
    },
    "epilepsy": {
        4: ("Tanıdıklık duygusu (deja vu)", "Sense of familiarity (deja vu)",
            "Temporal lob nöbetlerinde 'bunu yaşamıştım' duygusu sık anlatılır. Bu kayıttan kişinin bunu hissettiği bilinemez.",
            "A feeling of having lived this before is often told in temporal lobe seizures. This recording cannot show whether it was felt."),
        8: ("Fırtınadan dinginliğe geçiş", "From storm to calm",
            "Nöbetten sonra beyin bir süre yavaşlar; şaşkınlık ve yorgunluk bu evrede olağandır.",
            "After a seizure the brain slows for a while; confusion and tiredness are common then."),
        10: ("Genel nöbet deneyimi yorumu", "Overall seizure experience view",
             "Skor, sinyalin korunan yapısını özetler. Nöbet tanısı koymaz ya da dışlamaz.",
             "The score sums up preserved signal structure. It neither diagnoses nor rules out a seizure."),
    },
    "anesthesia": {
        4: ("Hatırlama ihtimali", "Chance of remembering",
            "Bu derinlikte anı oluşması beklenmez; nadiren sonradan parçalar anlatılır.",
            "Memory is not expected to form at this depth; fragments are rarely reported later."),
        8: ("Geri dönüş işareti", "Sign of return",
            "Sessizlikten sonra etkinliğin yeniden gelmesi, sönen bir beyinden ayıran en önemli izdir.",
            "Activity returning after silence is the most important trace separating this from a fading brain."),
        10: ("Genel askıda bilinç yorumu", "Overall suspended consciousness view",
             "Skor, baskılanma altında kalan yapıyı özetler. İyileşme tahmini değildir.",
             "The score sums up the structure left under suppression. It is not a prognosis."),
    },
    "meditation": {
        4: ("Anıları tepkisiz izleme", "Watching memories without reacting",
            "Sakin alfa-teta halinde anılar belirebilir ama kişiyi sürüklemez.",
            "In a calm alpha-theta state memories may surface without carrying the person away."),
        8: ("Uyku ile uyanıklık arası denge", "Balance between sleep and waking",
            "Ritim uykuya kaymadan yavaşlıyor; derin gevşeme tam bu sınırda yaşanır.",
            "The rhythm slows without slipping into sleep; deep relaxation lives on this edge."),
        10: ("Genel içe bakış yorumu", "Overall inward view",
             "Skor, düzenli ve uyumlu bir iç dinginliğe benzerliği özetler.",
             "The score sums up the resemblance to an ordered, coherent inner stillness."),
    },
    "normal": {
        4: ("Anılara erişim", "Access to memories",
            "Uyanık ve sakin bir beyin, anıları isteyerek çağırabilecek düzendedir.",
            "An awake, calm brain is organised enough to call up memories at will."),
        8: ("Eşikten uzaklık", "Distance from a threshold",
            "Bu kayıtta bilinç kaybına giden belirgin bir geçiş örüntüsü ölçülmüyor.",
            "No clear pattern of passing into unconsciousness is measured here."),
        10: ("Genel uyanık bilinç yorumu", "Overall waking consciousness view",
             "Skor, korunmuş ve uyumlu bir uyanıklığa benzerliği özetler.",
             "The score sums up the resemblance to preserved, coherent wakefulness."),
    },
}
_READING_SWAPS["other"] = {
    k: _READING_SWAPS["normal"][k] for k in (4,)
} | {
    8: ("Ara bölge", "The space in between",
        "Kayıt iki hal arasında olabilir. Daha uzun bir kayıt bunu netleştirebilir.",
        "The recording may lie between two states. A longer one could make this clearer."),
    10: ("Genel yorum", "Overall view",
         "Skor yalnızca ölçülen yapıyı özetler; kayıt türü belirsizdir.",
         "The score only sums up the measured structure; the recording type is unclear."),
}


def fit_readings(items: list[dict[str, Any]], scenario: str) -> list[dict[str, Any]]:
    """Return the 10 readings with death-specific items adapted to ``scenario``."""
    swaps = _READING_SWAPS.get(scenario, {})
    out = []
    for item in items:
        new = dict(item)
        if item["id"] in swaps:
            new["title_tr"], new["title_en"], new["text_tr"], new["text_en"] = swaps[item["id"]]
        out.append(new)
    return out


def build_expert(scenario: str) -> dict[str, Any]:
    """Return headline, plain summary and the three voices for a scenario."""
    v = VOICES.get(scenario, VOICES["other"])
    out: dict[str, Any] = {}
    for lang in ("tr", "en"):
        for field, text in v[lang].items():
            out[f"{field}_{lang}"] = text
        out[f"reading_{lang}"] = v["reading"][lang]
    return out


def clock(seconds: float, lang: str) -> str:
    """Write a duration the way people say it."""
    s = round(seconds)
    if s < 120:
        return f"{s} sn" if lang == "tr" else f"{s} s"
    if s < 7200:
        return f"{s // 60} dk" if lang == "tr" else f"{s // 60} min"
    h, m = s // 3600, s % 3600 // 60
    return f"{h} sa {m} dk" if lang == "tr" else f"{h} h {m} min"


# The film follows "the Spark", a point of light travelling through
# the recording. Four lines per state: setting out, descent, threshold, return.
SPARK: dict[str, dict[str, tuple[str, str, str, str]]] = {
    "terminal": {
        "tr": ("Kıvılcım, ışıkları birer birer sönen bir şehre giriyor. Acele etmiyor; burada sessizlik de konuşur.",
               "Sokaklar tenhalaşıyor. Kıvılcım, geride kalan her pencerenin önünde bir an duruyor.",
               "Şimdi tünelin ağzında. Dalga küçülüyor, küçülüyor ve ölçümün bittiği yere varıyor.",
               "Aletimiz burada susuyor. Kıvılcımın bundan sonra nereye gittiğini hiçbir EEG gösteremez."),
        "en": ("The Spark enters a city whose lights go out one by one. It does not hurry; silence speaks here too.",
               "The streets grow empty. The Spark pauses at every window still lit.",
               "Now it stands at the mouth of the tunnel. The wave shrinks and shrinks, until measurement ends.",
               "Here our instrument falls silent. No EEG can show where the Spark goes next."),
    },
    "dream": {
        "tr": ("Beden yatakta kıpırtısız. Kıvılcım perdeyi aralıyor: içeride gösteri çoktan başlamış.",
               "Merdivenler yukarı akıyor, tanıdık bir yüz başka bir sesle konuşuyor. Kıvılcım hiç şaşırmıyor, çünkü rüyada kimse şaşırmaz.",
               "Kum tepelerinin üstünde ikinci bir ay doğuyor. Kıvılcım uçabildiğini hatırlıyor.",
               "Sabah yaklaşıyor. Kıvılcım geri dönüyor; cebinde rüyadan kalma birkaç renk var."),
        "en": ("The body lies still. The Spark parts the curtain: inside, the show has already begun.",
               "Stairs flow upwards, a familiar face speaks in another voice. The Spark is not surprised; nobody is, in a dream.",
               "A second moon rises over the dunes. The Spark remembers that it can fly.",
               "Morning is near. The Spark returns with a few leftover colours in its pocket."),
    },
    "sleep": {
        "tr": ("Kıvılcım bir tekneye biniyor. Deniz ağır ağır nefes alıyor.",
               "Aşağıda gece bekçileri çalışıyor: günün anıları raflara diziliyor, yorgun hücreler yıkanıyor.",
               "Dalgalar dağ kadar büyüyor ama kimseyi korkutmuyor. En derin yerde deniz en sakin halinde.",
               "Dip bir son değil. Kıvılcım yavaşça yükseliyor; sırada belki bir rüya var."),
        "en": ("The Spark boards a small boat. The sea is breathing slowly.",
               "Below, the night shift is at work: the day's memories go on their shelves, tired cells are rinsed clean.",
               "The waves grow tall as hills and frighten no one. At its deepest the sea is calmest.",
               "The bottom is not an ending. The Spark rises gently; perhaps a dream comes next."),
    },
    "epilepsy": {
        "tr": ("Kıvılcım güneşli bir meydanda yürüyor. Ufukta bir bulut hızla büyüyor.",
               "Birden herkes aynı anda alkışlamaya başlıyor, aynı ritimle, durmadan. Kıvılcım kendi sesini duyamıyor.",
               "Fırtınanın tam ortası. Gök her saniye aynı yerden çakıyor.",
               "Ve yağmur diniyor. Meydan ıslak, şehir yerinde. Kıvılcım birinin elini tutup bekliyor."),
        "en": ("The Spark crosses a sunny square. On the horizon a cloud is growing fast.",
               "Suddenly everyone claps at once, in one rhythm, without pause. The Spark cannot hear its own voice.",
               "The heart of the storm. Lightning strikes the same place every second.",
               "And the rain stops. The square is wet, the city still stands. The Spark holds someone's hand and waits."),
    },
    "anesthesia": {
        "tr": ("Kıvılcım, lambaları kısılmış büyük bir evin kapısında. Birisi bu geceyi dikkatle planlamış.",
               "Odalarda saatler durmuş. Bir ışık yanıyor, sönüyor, uzun bir aradan sonra yeniden yanıyor.",
               "Kıvılcım kristal bir koridorda asılı kalıyor. Ne ileri ne geri; yalnızca bekliyor.",
               "Kapı kilitli değil. Işık her geri geldiğinde ev, burada olduğunu söylüyor."),
        "en": ("The Spark stands at the door of a great house with its lamps turned low. Someone has planned this night with care.",
               "The clocks in the rooms have stopped. A light comes on, goes out, and after a long pause comes on again.",
               "The Spark hangs in a crystal corridor, neither forward nor back, simply waiting.",
               "The door is not locked. Each time the light returns, the house says it is still here."),
    },
    "meditation": {
        "tr": ("Kıvılcım bir gölün kıyısına oturuyor. Yapacak hiçbir şey yok, ne güzel.",
               "Düşünceler balık gibi geçiyor. Kıvılcım hiçbirini yakalamıyor, hepsine selam veriyor.",
               "Yapraklar bir bir açılıyor: önce nefes, sonra beden, sonra geniş bir sessizlik.",
               "Göl hâlâ orada. Kıvılcım kalkarken suyun durgunluğunu yanına alıyor."),
        "en": ("The Spark sits down by a lake. There is nothing to do, how lovely.",
               "Thoughts swim past like fish. The Spark catches none and greets them all.",
               "Petals open one by one: first the breath, then the body, then a wide silence.",
               "The lake is still there. The Spark gets up and takes its stillness along."),
    },
    "normal": {
        "tr": ("Kıvılcım gündüz vakti kalabalık bir şehre giriyor. Her pencerede ışık, her köşede bir konuşma.",
               "Bodrum katında alışkanlıklar çay demliyor. Fark etmeden verdiğimiz kararlar burada pişiyor.",
               "Kıvılcım bir eşik arıyor, bulamıyor. Kapıların hepsi içeriden açık.",
               "Yolculuk başladığı yerde bitiyor: şu anda bu filmi izleyen farkındalıkta."),
        "en": ("The Spark enters a crowded city at midday. Light in every window, talk on every corner.",
               "In the basement, habits are brewing tea. The choices we make without noticing are cooked up here.",
               "The Spark looks for a threshold and finds none. Every door stands open from the inside.",
               "The journey ends where it began: in the awareness watching this film."),
    },
    "other": {
        "tr": ("Kıvılcım sisli bir köprüde. İki kıyı da uzakta.",
               "Bir ses geliyor, sonra bir başkası. Hangisi yakın, seçmek zor.",
               "Köprünün ortasında durup dinliyor. Bazen en dürüst cevap, henüz bilmiyorum olur.",
               "Sis dağılırsa yol görünür. Daha uzun ve temiz bir kayıt o rüzgârdır."),
        "en": ("The Spark is on a bridge in the fog. Both shores are far away.",
               "One sound arrives, then another. Which is closer is hard to tell.",
               "It stops halfway and listens. Sometimes the most honest answer is: I do not know yet.",
               "If the fog lifts, the road appears. A longer, cleaner recording is that wind."),
    },
}


def _turning_point(
    timeline: list[dict[str, Any]], names: dict[str, tuple[str, str]], ending: bool
) -> tuple[str, str, str | None]:
    """Describe where one state gives way to another, and name the new state."""
    # Two neighbouring windows must agree, so that a single odd window is ignored.
    steady = [
        (a["t"], a["key"]) for a, b in pairwise(timeline)
        if a["key"] == b["key"] and a["key"] != "other"
    ]
    changes = [(b, x, y) for (_, x), (b, y) in pairwise(steady) if x != y]
    if changes:
        # The change into silence matters most; otherwise the first one.
        t, before, after = changes[-1] if ending else changes[0]
        (btr, ben), (atr, aen) = names[before], names[after]
        more = len(changes) - 1
        tail_tr = f" Sonra {more} kez daha hal değişiyor." if more and not ending else ""
        tail_en = f" The state changes {more} more times after that." if more and not ending else ""
        return (
            f"Kaydın {clock(t, 'tr')} noktasında iz değişiyor: “{btr}” örüntüsü "
            f"“{atr}” örüntüsüne dönüyor.{tail_tr}",
            f"At {clock(t, 'en')} the trace changes: “{ben}” turns into “{aen}”.{tail_en}",
            after,
        )
    return (
        "Keskin bir dönemeç yok; kayıt aynı halin içinde ilerliyor. Kıvılcım burada sıçramıyor, "
        "derinleşiyor.",
        "There is no sharp turn; the recording stays within one state. The Spark does not leap "
        "here, it goes deeper.",
        None,
    )


def build_story(
    scenario: str, verdict: dict[str, str], evidence: list[dict[str, str]], synchrony: float,
    seen: dict[str, Any], readings: list[dict[str, Any]], names: dict[str, tuple[str, str]],
    total_s: float, seal: dict[str, Any], confidence: float, seed: int = 0,
    context: str | None = None,
) -> list[dict[str, Any]]:
    """Compose the eight film chapters of one recording from its own measurements."""
    descent, calm, back = portrait.FILM_FORMS[scenario]
    film = journeys.plan(scenario, context, seed, {
        "forms": (None, descent, calm, "scenario", back), "titles": portrait.FILM_TITLES[scenario],
        "lines": tuple(zip(SPARK[scenario]["tr"], SPARK[scenario]["en"], strict=True))})
    tr, en = ([line[n] for line in film["lines"]] for n in (0, 1))
    fact_tr = " ".join(f"{x['text_tr']}: {x['value_tr']}." for x in evidence[:2])
    fact_en = " ".join(f"{x['text_en']}: {x['value_en']}." for x in evidence[:2])
    near, near_en = journeys.near(seed, synchrony)
    near_form, descent, calm, edge_form, back = film["forms"]
    near_form = near_form or (
        "lattice" if synchrony >= 0.65 else "network" if synchrony >= 0.35 else "spiral")
    wave = journeys.wave_line(seed)
    begin, trace, two, turn = film["common"]
    turn_tr, turn_en, after = _turning_point(seen["timeline"], names, scenario == "terminal")
    down, edge, home = film["titles"]
    pace, soil = portrait.rhythm(seal), portrait.ground(seal)
    peaks, sign = portrait.moments(seal), portrait.signature(scenario, seal, total_s)
    # Item 9 is about the limits of measuring and 10 sums up, so neither lends its shape.
    top = max((x for x in readings if x["id"] < 9), key=lambda x: x["score"])
    mine = readings[-1] if scenario != "other" else top
    sure = f"{100 * confidence:.0f}"

    def first(text: str) -> str:
        return text.replace("? ", "?|").replace(". ", ".|").split("|")[0]

    chapters = [
        ("brain", *begin,
         f"{tr[0]} Önünde {clock(total_s, 'tr')} süren bir kayıt var. {pace[0]}",
         f"{en[0]} Ahead lies a recording of {clock(total_s, 'en')}. {pace[1]}"),
        ("trace", *trace,
         f"{wave[0]} {fact_tr}",
         f"{wave[1]} {fact_en}"),
        (near_form, *two,
         f"Beynin iki bölgesi yüzde {100 * synchrony:.0f} uyumda: {near}.",
         f"Two regions of the brain are {100 * synchrony:.0f} percent in step: they {near_en}."),
        (descent, *down, f"{tr[1]} {soil[0]}", f"{en[1]} {soil[1]}"),
        (portrait.STATE_FORM[after] if after and not context else calm, *turn,
         f"{turn_tr} {peaks[0]}", f"{turn_en} {peaks[1]}"),
        (edge_form, *edge, f"{tr[2]} {sign[0]}", f"{en[2]} {sign[1]}"),
        (f"reading:{top['id']}", "Yapay zekânın yorumu", "The AI's reading",
         f"{verdict['title_tr']}. {mine['title_tr']}: yüzde {100 * mine['score']:.0f}. "
         + first(mine["text_tr"]),
         f"{verdict['title_en']}. {mine['title_en']}: {100 * mine['score']:.0f} percent. "
         + first(mine["text_en"])),
        (back, *home,
         f"{tr[3]} " + (f"Bu okumaya güvenim yüzde {sure}." if scenario != "other" else
                        "Bu kayda tek bir ad veremiyorum."),
         f"{en[3]} " + (f"My confidence in this reading is {sure} percent."
                        if scenario != "other" else "I cannot give this recording one name.")),
    ]
    return [
        {"t": n, "form": form, "title_tr": ttr, "title_en": ten, "text_tr": xtr, "text_en": xen}
        for n, (form, ttr, ten, xtr, xen) in enumerate(chapters)
    ]
