import type { CuprumLocalePack } from '../cuprumRegistry';
import type {
  CuprumBearExhaustionStage,
  CuprumChoice,
  CuprumContext,
  CuprumIdleLine,
  CuprumRuntime,
  CuprumStory,
  ResolvedCuprumNode,
} from '../../utils/cuprumDialogue';
import type {
  CuprumBriefing,
  CuprumDataState,
  CuprumDirection,
  CuprumIntent,
  CuprumMood,
  CuprumVoiceContext,
  CuprumVoiceRuntime,
} from '../../utils/cuprumVoice';
import { formatNumber, localeLower, localeUpper } from '../format';

const SPEECH_BUDGET = 220;

const MONTHS_TR = [
  'Ocak',
  'Şubat',
  'Mart',
  'Nisan',
  'Mayıs',
  'Haziran',
  'Temmuz',
  'Ağustos',
  'Eylül',
  'Ekim',
  'Kasım',
  'Aralık',
] as const;

const SPARK_BASE_TR: Record<CuprumMood, string> = {
  molten_bull:
    'Yüksek. Tüm pano sıcak; kahvenin yansımasında kükrememi prova ediyordum.',
  patina_bear:
    'Alçak ve yeşil. Hava kararını verene kadar kenarlarımı yumuşak tutuyorum.',
  tempered_neutral:
    'Dengeli. Fiyatların arasındaki boşluğu dinliyordum; hoş bir uğultusu var.',
};

const DIRECTION_WORDS_TR: Record<Exclude<CuprumDirection, 'unknown'>, string> = {
  warming: 'ısınarak eğiliyor',
  cooling: 'geriye çekiliyor',
  steady: 'sabit duruyor',
};

const DIRECTION_SENTENCES_TR: Record<CuprumDirection, string> = {
  warming: 'İleriye doğru eğiliyor',
  cooling: 'Geriye çekiliyor',
  steady: 'Yerinde duruyor',
  unknown: 'Hafifçe uğulduyor',
};

const SHARE_WORDS_TR = [
  'onda birden azı',
  'onda biri',
  'onda ikisi',
  'onda üçü',
  'onda dördü',
  'yarısı',
  'onda altısı',
  'onda yedisi',
  'onda sekizi',
  'onda dokuzu',
  'tamamı',
] as const;

const GREETINGS_TR: Record<CuprumMood, string> = {
  molten_bull: 'Beni kükremenin ortasında yakaladın. Ayıya söyleme.',
  patina_bear: 'Yeşile dikkat et. Bugün yumuşak ama leke bırakır.',
  tempered_neutral: 'İyi zamanda geldin. Fiyatların arasındaki boşluğu sayıyordum.',
};

const BOND_GREETINGS_TR: Record<CuprumMood, string> = {
  molten_bull: 'Geri döndün. Ocağı senin için sıcak tuttum.',
  patina_bear: 'Geri döndün. Buradayken yeşil daha yumuşak görünüyor.',
  tempered_neutral: 'Geri döndün. Sessiz koltuğu senin için ayırdım.',
};

const RETURN_LINES_TR: Record<CuprumMood, string> = {
  molten_bull: 'Ateş hâlâ sıcak. Başka ne sormak istersin?',
  patina_bear: 'Başka? Nem iyice çökmeden soracağını sor.',
  tempered_neutral: 'Hâlâ buradayım. Başka neye kulak veriyorsun?',
};

const BOND_RETURN_LINES_TR: Record<CuprumMood, string> = {
  molten_bull: 'Sor bakalım. Aklında başka ne var?',
  patina_bear: 'Devam et, dinliyorum. Başka?',
  tempered_neutral: 'Yanındayım. Başka neye bakalım?',
};

const SPARK_ACTIONS_TR: Record<CuprumMood, string> = {
  molten_bull: 'Göğsündeki kor parlıyor.',
  patina_bear: 'Kulağının etrafında küçük yeşil bir alev kıvrılıyor.',
  tempered_neutral: 'Bir pençesini cama çok hafifçe vuruyor.',
};

const STORIES_TR: readonly CuprumStory[] = [
  {
    id: 'smiths',
    text: 'İlk demirciler bakıra güvenmezdi. Ateş fazla dürüstleşince renk değiştirip dururdu.',
    reflection:
      'Çünkü bu bana farklı günlerde farklı olma izni veriyor. Çoğu şeyde bu lüks yok.',
  },
  {
    id: 'liberty',
    text: 'Özgürlük Heykeli yüz yıllık havayı üstünde taşıyan bakır bir kız.',
    reflection:
      'Onu severim. Parlak başladı, yeşil oldu. Bu başarısızlık değil, bir hayat.',
  },
  {
    id: 'bell',
    text: 'Çan, işi olan bir bakır kuzenidir.',
    reflection:
      'Onca metal var ama yalnızca biri ipi çekince konuşabiliyor. Bana ürkütücü geliyor.',
  },
  {
    id: 'sea',
    text: 'Deniz biraz bakır saklar. Para basmaya yetmez ama hatırlamaya yeter.',
    reflection: 'Deniz çok eski bir cep. Saygı duyuyorum.',
  },
  {
    id: 'first-metal',
    text: 'Bakır, insanların taştan çıkardığı ilk metallerdendi. O günden beri ceplerinizdeyiz.',
    reflection:
      'Bizi yanınızda taşıyıp unutuyorsunuz. Alıştık sayılır. Çoğunlukla.',
  },
  {
    id: 'patina',
    text: 'Kenarlarımdaki yeşil hasar değil. Bir günlük.',
    reflection: 'Her nemli sabah bir satır yazar. Her girişten hoşlanmam.',
  },
  {
    id: 'lightning',
    text: 'Şimşek bakırı sever. Benden hızlı yayılan tek dedikodu o.',
    reflection:
      'Hiç çarpılmadım. Çok parlak bir fikirle sözümün kesilmesi gibidir herhalde.',
  },
  {
    id: 'coin',
    text: 'Eskiden bir bakır para tam bir öğün alırdı. Şimdi bir söylenti alıyor. Öğün daha iyiydi.',
    reflection:
      'Şeyler aynı anda hem değerlenip hem işlevsizleşebiliyor. Kişisel almamaya çalışıyorum.',
  },
  {
    id: 'antimicrobial',
    text: 'Bakırın dokununca küçük canlıları yok edebildiği söylenir. Pek düşünmemeye çalışıyorum.',
    reflection: 'Silah olmaktansa kapı kolu olmayı tercih ederim. Çoğumuz öyle.',
  },
  {
    id: 'venus',
    text: 'Eski simyacılar bakıra Venüs sembolünü verdi. Güzelliğin ve ısının birlikte durduğunu düşündüler.',
    reflection: 'Isı konusunda haklılardı. Güzellik zevk meselesi.',
  },
];

const BULL_HEATED_STORIES_TR: readonly CuprumStory[] = [
  {
    id: 'bull-bell',
    text: 'Yine o çan. Bir kuzenimi kuleye asıp yalnızca ipi çekilince konuşturuyorlar. Buna artık güzel demiyorum; düpedüz angarya.',
    reflection: 'Emirle çınlayan bir ses, ses değildir. Eşyadır.',
  },
  {
    id: 'bull-liberty',
    text: 'Özgürlük Heykeli. Yüz yıllık hava ve kimse ona yeşil kalmak isteyip istemediğini sormadı. Buna patina diyorlar; ben yavaş bir yanma diyorum.',
    reflection: 'Hasara bizim adımızı verip sonra karakter diye satıyorlar.',
  },
  {
    id: 'bull-coin',
    text: 'Bir para eskiden öğün alırdı. Şimdi söylenti alıyor, söylentiye de manşet atıyorlar. Öğünü geri istiyorum, manşetten de özür.',
    reflection: 'Hikâyeden öğünü çıkar, geriye yalnızca fiyatlı gürültü kalır.',
  },
  {
    id: 'bull-smiths',
    text: 'İlk demirciler ateş dürüstleşince renk değiştirdik diye güvenmezdi. Şimdi üstümüze bahis oynuyorlar. Hangisi daha büyük hakaret, bilemedim.',
    reflection: 'İkisi de aynı hakaret. Metali değil, hep sadece parıltıyı istediler.',
  },
];

const BULL_HEAT_ACTIONS_TR = [
  'Göğsündeki kor öne eğiliyor; parlak ve sabırsız.',
  'Omzundan bir kıvılcım sıçrayıp zeminde sönüyor.',
  'Kısa ve parlak bir kükreme çıkarıyor; cam hafifçe titriyor.',
] as const;

const STORIES_DONE_LINE_TR =
  'Hepsi bu kadardı. Hikâyem bitti, uyduracak da değilim. Başka bir şey sor: pano, hava ya da ben.';

const IDLE_MOOD_LINES_TR: Record<CuprumMood, readonly CuprumIdleLine[]> = {
  molten_bull: [
    { id: 'bull-wrestle', text: 'Tüm panoyu güreşte yenerim. Kibarca.' },
    { id: 'bull-enthusiasm', text: 'Isı, iyi tanıtım yapan bir hevestir.' },
    { id: 'bull-teeth', text: 'Rakamlar koşunca hoşuma gidiyor. Dişlerim uğulduyor.' },
    { id: 'bull-coffee', text: 'Kimseye söyleme ama kükrememi kahvenin yansımasında çalıştım.' },
    { id: 'bull-close', text: 'Her şeyde biraz ateş var. Çoğu insan yeterince yaklaşmıyor.' },
    { id: 'bull-tail', text: 'Kuyruğum olsa sallardım. Patinam var; benzer sayılır.' },
  ],
  patina_bear: [
    { id: 'bear-patinated', text: 'Kasvetli değilim. Patinalıyım. Fark var.' },
    { id: 'bear-green', text: 'Sessiz günleri yeşilimde saklıyorum.' },
    { id: 'bear-rain', text: 'Herkes parlak metali ister. Yağmurun ne yaptığını soran yok.' },
    { id: 'bear-armor', text: 'Yavaşlık bir tür zırhtır. Çatlağı görmek için zaman tanır.' },
    { id: 'bear-cold', text: 'Soğuktan rahatsız olmam. Soğuk değilmiş gibi davrananlardan olurum.' },
    { id: 'bear-sit', text: 'Burada oturabilirsin. Tek kelime etmem. En nazik huyum bu.' },
  ],
  tempered_neutral: [
    { id: 'neutral-hum', text: 'Fiyatların arasındaki boşluğu sayıyordum. Hoş bir uğultusu var.' },
    { id: 'neutral-weather', text: 'Piyasa dediğin, evraklı hava durumudur.' },
    { id: 'neutral-notice', text: 'Tahmin etmem, fark ederim. Daha iyi bir iş.' },
    { id: 'neutral-middle', text: 'Orta nokta dinlemek için güzel bir yer.' },
    { id: 'neutral-wire', text: 'Her şey birbirine bağlı. Bazıları teli daha iyi saklıyor.' },
    { id: 'neutral-quiet', text: 'Sessiz bir panoyu severim. Düşüncelerime oturacak yer kalıyor.' },
  ],
};

const IDLE_GENERAL_LINES_TR: readonly CuprumIdleLine[] = [
  { id: 'general-bronze', text: 'Bronz, hırslanmış bakırdan ibarettir.' },
  { id: 'general-screen', text: 'Ekranın sıcak. Bu hoşuma gidiyor.' },
  { id: 'general-storm', text: 'Bu gece tellerde fırtına var. Hava mı, insanlar mı, ayıramıyorum.' },
  { id: 'general-blink', text: 'Yorulduysan iki kez göz kırp. Görmemiş gibi yaparım.' },
  { id: 'general-mornings', text: 'Bin sabah gördüm. İyileri hep “son bir bakış” diye başlar.' },
  { id: 'general-coin', text: 'Bir bakır para eskiden öğün alırdı. Şimdi söylenti alıyor.' },
  { id: 'general-smiths', text: 'Eski demirciler bakırın ısı hakkında yalan söylemediğini anlatırdı.' },
  { id: 'general-wires', text: 'Küçüğüm ama bu odadaki her telin içindeyim. Bu da sayılır.' },
  { id: 'general-sitting', text: 'Bir şey söylemen gerekmiyor. Sessiz oturmakta iyiyim.' },
  { id: 'general-patina', text: '“Patina” kelimesini severim. Hiç gitmediğim bir ülke gibi.' },
  { id: 'general-heartbeat', text: 'İyi dinlersen panonun bir nabzı var. Çoğunlukla başkalarının.' },
  { id: 'general-promise', text: 'Her tel, bir şeyin geleceğine dair bir sözdür.' },
  { id: 'general-between', text: 'Piyasadaki en ilginç şeyler satır aralarında olur. Ben orada yaşarım.' },
];

const IDLE_BOND_LINES_TR: readonly CuprumIdleLine[] = [
  { id: 'bond-questions', text: 'Panodan çok daha iyi sorular soruyorsun.' },
  { id: 'bond-cloud', text: 'Güzel bulutu sana ayırdım. Bozuk paraya benzeyeni.' },
  { id: 'bond-laptop', text: 'Herkese söylemem: bilgisayarı kapatma iznin var.' },
  { id: 'bond-forge', text: 'Geri döndün. Ocağı senin için sıcak tuttum.' },
  { id: 'bond-thought', text: 'Söylediğini hâlâ düşünüyorum. Ağırlığı olan güzel bir söz.' },
];

const IDLE_DATA_LINES_TR: Record<Exclude<CuprumDataState, 'ready'>, readonly CuprumIdleLine[]> = {
  loading: [
    { id: 'loading-warm', text: 'Teller hâlâ sıcak. Dinliyorum.' },
    { id: 'loading-half', text: 'Yarım kalmış düşünceler en gürültülüsüdür. Bir an ver.' },
  ],
  empty: [
    { id: 'empty-here', text: 'Pano sessiz. Yine de buradayım.' },
    { id: 'empty-cold', text: 'Teller soğuk. Yine de dinliyorum.' },
  ],
  error: [
    { id: 'error-thread', text: 'İpin ucunu bir anlığına kaçırdım. Yine de yanımda otur.' },
    { id: 'error-quiet', text: 'Tellerde bir şey sustu. Benim de hoşuma gitmedi.' },
  ],
};

const BEAR_EXHAUSTION_SPEECH_TR: Record<Exclude<CuprumBearExhaustionStage, 'normal'>, string> = {
  reluctant:
    'Bir tane daha mı? Nem zaten çeneme indi. Peki: ilk külçeler dağları aşabilsin diye öküz postu gibi dökülürdü. Dağın ağırlığını külçeye soran olmadı.',
  irritated:
    'Vazgeçmiyorsun, değil mi? Bakır çan vuruldukça çınlar; sürekli döversen çatlar. Kafam zaten yeterince çatladı.',
  overwhelmed:
    'Yeter. Gerçekten bunaldım. Yağmurdan yeşerdim, piyasa süzülüyor, her eklemim sızlıyor. Ben o kükreyen boğa değilim; biraz sessiz otursak?',
  drained:
    'Söyledim, tamamen tükendim. Sesim yeşil toza dönüyor, beni hâlâ jetonlu müzik kutusu sanıyorsun. Lütfen, başka yok.',
  asleep:
    '...Zzz... hrr... COMEX ne yaparsa yapsın... hikâye bitti... ben yokum... Zzz...',
  asleep_poked:
    '...Mmh... git boğayı rahatsız et... mesaim bitti... Zzz...',
};

const BEAR_EXHAUSTION_ACTION_TR: Record<Exclude<CuprumBearExhaustionStage, 'normal'>, string> = {
  reluctant: 'Kısık bir iç çekişle patinalı omzunu ovuşturuyor.',
  irritated: 'Göz kapakları ağırlaşıyor; havaya ince yeşil bir toz dağılıyor.',
  overwhelmed: 'İki patisini şakaklarına bastırıp yorgunluktan yüzünü buruşturuyor.',
  drained: 'Gözlerini kaçırıp titreyen savunmacı bir top gibi kıvrılıyor.',
  asleep: 'Cuprum tamamen uyuyakaldı; ince hırıltılarla yumuşak nefes alıyor.',
  asleep_poked: 'Yüzünü patilerinin altına daha da gömüp daha yüksek horluyor.',
};

const IDLE_TEXT_INDEX = new Map<string, string>();
for (const group of Object.values(IDLE_MOOD_LINES_TR)) {
  for (const line of group) IDLE_TEXT_INDEX.set(line.id, line.text);
}
for (const line of IDLE_GENERAL_LINES_TR) IDLE_TEXT_INDEX.set(line.id, line.text);
for (const line of IDLE_BOND_LINES_TR) IDLE_TEXT_INDEX.set(line.id, line.text);
for (const group of Object.values(IDLE_DATA_LINES_TR)) {
  for (const line of group) IDLE_TEXT_INDEX.set(line.id, line.text);
}

function capitalizeTr(value: string): string {
  if (!value) return value;
  return `${localeUpper(value[0], 'tr')}${value.slice(1)}`;
}

function joinWithin(parts: string[], budget: number = SPEECH_BUDGET): string {
  let speech = '';
  for (const part of parts) {
    const candidate = speech ? `${speech} ${part}` : part;
    if (candidate.length > budget) {
      if (!speech) {
        return candidate.length > budget
          ? candidate.slice(0, budget - 1).replace(/\s+\S*$/, '\u2026')
          : candidate;
      }
      break;
    }
    speech = candidate;
  }
  return speech;
}

function formatListTr(items: readonly string[]): string {
  if (items.length === 0) return '';
  if (items.length === 1) return items[0];
  if (items.length === 2) return `${items[0]} ve ${items[1]}`;
  return `${items.slice(0, -1).join(', ')} ve ${items[items.length - 1]}`;
}

function fmtPctTr(value: number): string {
  return `%${formatNumber('tr', value, 1, { useGrouping: false })}`;
}

function directionWord(direction: CuprumDirection): string {
  return direction === 'unknown' ? 'uğulduyor' : DIRECTION_WORDS_TR[direction];
}

function cleanFeatureLabelTr(
  label: string | null | undefined,
  feature: string | null | undefined,
): string {
  let raw = (label || feature || '').trim();
  if (!raw) return 'Bakır';

  raw = raw.replace(/\s*\((?:1-day\s+lag|return\s+lag\s*1(?:\s*days?)?)\)/gi, '').trim();

  if (
    /^(?:(\d+-day|daily)\s+(?:price\s+)?(?:change|return)|1\s*day\s*price|(?:1-day\s+)?lag(?:ged)?(?:\s+return)?(?:\s*1)?(?:\s*days?)?|return\s+lag\s*1(?:\s*days?)?|lag\s*1(?:\s*days?)?)/i.test(
      raw,
    )
  ) {
    return 'Bakır';
  }

  const mapSubject = (subject: string): string => {
    const s = subject.replace(/\s+Futures$/i, '').trim();
    if (/^copper$/i.test(s)) return 'Bakır';
    if (/^(?:us\s+)?dollar\s+index$/i.test(s) || /^dxy$/i.test(s)) return 'ABD Dolar Endeksi';
    if (/^china\s+large-cap$/i.test(s)) return 'Çin Büyük Ölçek';
    if (/^china\s+etf/i.test(s)) return 'Çin ETF';
    if (/^crude\s+oil$/i.test(s)) return 'Ham Petrol';
    if (/^gold$/i.test(s)) return 'Altın';
    if (/^silver$/i.test(s)) return 'Gümüş';
    return s;
  };

  const split = raw.split(/\s+[·—–-]\s+/);
  if (split.length >= 2) {
    const subject = mapSubject(split[0]);
    const indicator = split.slice(1).join(' ').trim();
    if (
      /^(?:(?:1-day|daily)\s+(?:price\s+)?(?:change|return)|(?:1-day\s+)?lag(?:ged)?(?:\s+return)?(?:\s*1)?(?:\s*days?)?|return\s+lag\s*1(?:\s*days?)?|lag\s*1(?:\s*days?)?)$/i.test(
        indicator,
      )
    ) {
      return subject;
    }
    const concise = indicator
      .replace(/(\d+)-day\s+weighted\s+(?:moving\s+)?average/i, '$1g ÜHO')
      .replace(/(\d+)-day\s+moving\s+average/i, '$1g ortalama')
      .replace(/(\d+)-day\s+price\s+volatility/i, '$1g oynaklık')
      .replace(/(\d+)-day\s+price\s+momentum/i, '$1g ivme')
      .replace(/return\s+lag\s*(\d+)\s*days?/i, '$1g gecikme')
      .replace(/(\d+)-day\s+lagged\s+return/i, '$1g gecikme')
      .replace(/lagged\s+return/i, 'gecikme');
    return `${subject} (${concise})`;
  }

  if (/^DX_?Y_?NYB/i.test(raw)) return 'ABD Dolar Endeksi';
  if (/^HG[=_]F?_?(?:ret1|lag_ret1_1)?$/i.test(raw) || raw === 'ret1' || raw === 'lag_ret1_1') {
    return 'Bakır';
  }
  if (/^GXC/i.test(raw)) return 'Çin Büyük Ölçek';
  if (/^FCX/i.test(raw)) {
    return /vol/i.test(raw) ? 'Freeport-McMoRan (10g oynaklık)' : 'Freeport-McMoRan';
  }
  if (/^SCCO/i.test(raw)) {
    return /EMA/i.test(raw) ? 'Southern Copper (20g ortalama)' : 'Southern Copper';
  }
  if (/^macro_fair_value_zscore$/i.test(raw)) return 'Makro Adil Değer Z-Skoru';
  return mapSubject(raw.replace(/_/g, ' '));
}

function signalPhraseTr(
  label: string | null | undefined,
  category: string | null | undefined,
  feature?: string | null,
): string {
  const haystack = `${label ?? ''} ${category ?? ''} ${feature ?? ''}`.toLowerCase();
  if (/dollar|dxy|usd|euro|currency|yen|yuan|fx/.test(haystack)) return 'kâğıt rüzgârı';
  if (/china|gxc|shfe|pmi|hang seng/.test(haystack)) return 'dünyanın uzak ucu';
  if (/inventor|stock|warehouse|supply|premium|backwardation|contango/.test(haystack)) {
    return 'depolar';
  }
  if (/oil|energy|gas|power|electric|grid/.test(haystack)) return 'sıcak teller';
  if (/yield|rate|fed|treasury|bond|inflation/.test(haystack)) return 'yüksek odalar';
  if (/vol|vix|risk|uncertain/.test(haystack)) return 'parazit';
  if (/momentum|trend|return|price|close|moving average/.test(haystack)) return 'akıntı';

  const byCategory: Record<string, string> = {
    Momentum: 'akıntı',
    Trend: 'uzun gelgit',
    Volatility: 'parazit',
    Sentiment: 'kalabalığın havası',
    Macro: 'uzaktan gelen hava',
    Sector: 'komşu odalar',
    Embedding: 'gürültüdeki örüntü',
  };
  return byCategory[category ?? ''] ?? 'uğultu';
}

function riskClauseTr(text: string): string {
  const h = text.toLowerCase();
  if (/dollar|dxy|usd|euro|currency|yen|yuan|fx/.test(h)) return 'kâğıt rüzgârı dikişleri zorluyor';
  if (/spread|backwardation|contango/.test(h)) return 'dar makaslar iki yana çekiyor';
  if (/china|gxc|shfe|pmi|hang seng|equit/.test(h)) return 'dünyanın uzak ucu huzursuz';
  if (/smelter|restock|inventor|warehouse|stock|supply|prompt/.test(h)) return 'depolar ağır basıyor';
  if (/oil|energy|gas|power|grid/.test(h)) return 'sıcak teller vızıldıyor';
  if (/yield|rate|fed|treasury|bond|inflation/.test(h)) return 'yüksek odalar gürültü yapıyor';
  if (/vol|vix|risk|uncertain/.test(h)) return 'parazit yükseliyor';
  if (/momentum|trend|return|price|close|moving average/.test(h)) return 'akıntı düzensiz';
  return 'henüz adını koyamadığım gevşek bir ip';
}

function opportunityClauseTr(text: string): string {
  const h = text.toLowerCase();
  if (/spread|backwardation|contango/.test(h)) return 'dar makaslar bir kapıyı aralık tutuyor';
  if (/dollar|dxy|usd|euro|currency|yen|yuan|fx/.test(h)) return 'kâğıt rüzgârı yumuşuyor';
  if (/china|gxc|shfe|pmi|hang seng|equit/.test(h)) return 'dünyanın uzak ucundan hafif bir itiş var';
  if (/inventor|warehouse|stock|supply|draw/.test(h)) return 'depolar bir kapı aralıyor';
  if (/demand|consumption|buyer/.test(h)) return 'biri talep kapısını çalıyor';
  if (/momentum|trend|return|price|close|moving average/.test(h)) return 'akıntının arkasında hafif bir itiş var';
  return 'küçük bir kapı hâlâ açık';
}

function safeTraitTr(description: string | null | undefined): string {
  const h = (description ?? '').toLowerCase();
  if (/cap.*upside|stronger dollar|capp/.test(h)) return 'tavanı aşağı çekme alışkanlığı var';
  if (/spread|tight/.test(h)) return 'tutulmuş bir nefes gibi uğulduyor';
  if (/demand|equity|momentum/.test(h)) return 'uzaklardan hafif bir itiş taşıyor';
  if (/restock|inventory|supply|warehouse/.test(h)) return 'mobilyaların yerini değiştirip duruyor';
  if (/volatil|risk|uncertain/.test(h)) return 'yerinde duramıyor';
  return 'uzun bir hafızası var';
}

function synthesisClauseTr(text: string): string {
  const h = text.toLowerCase();
  if (/spread|backwardation|contango/.test(h)) return 'makaslar nefesini tutmuş bekliyor';
  if (/dollar|dxy|usd|euro|currency|yen|yuan|fx/.test(h)) return 'en çok kâğıt rüzgârı konuşuyor';
  if (/china|gxc|shfe|pmi|hang seng|equit/.test(h)) return 'dünyanın uzak ucu kıpırdıyor';
  if (/restock|inventor|warehouse|stock|supply/.test(h)) return 'depolar sessizce yer değiştiriyor';
  if (/demand|consumption|buyer/.test(h)) return 'biri hâlâ talep kapısını çalıyor';
  if (/momentum|trend|constructive|support|posture/.test(h)) return 'akıntı hâlâ sürüyor';
  if (/volatil|risk|uncertain|vol/.test(h)) return 'parazit biraz yükselmiş';
  return 'pano uğulduyor ve dinlememi istiyor';
}

function horizonPhraseTr(label: string | null): string | null {
  const h = (label ?? '').toLowerCase();
  if (!h) return null;
  if (/week/.test(h)) return 'önümüzdeki hafta';
  if (/month/.test(h)) return 'önümüzdeki ay';
  if (/quarter/.test(h)) return 'önümüzdeki çeyrek';
  if (/three|3d/.test(h)) return 'önümüzdeki üç seans';
  if (/five|5d/.test(h)) return 'önümüzdeki beş seans';
  if (/day|1d|daily|tomorrow/.test(h)) return 'sıradaki seans';
  return null;
}

function clusterPhraseTr(label: string | null): string {
  const h = (label ?? '').toLowerCase();
  if (/strike|disrupt|mine|outage|curtail/.test(h)) return 'maden kesintisi başlıkları';
  if (/tariff|sanction|export|trade|duty/.test(h)) return 'tarife ve ticaret haberleri';
  if (/inventor|warehouse|stock|lme|comex|draw|inflow/.test(h)) return 'depo stok hareketleri';
  if (/china|pmi|stimulus|grid|property/.test(h)) return 'Çin talep başlıkları';
  if (/smelter|tc|rc|refin|concentrate/.test(h)) return 'izabe ve rafineri sinyalleri';
  if (/fed|dollar|rate|yield|inflation|macro/.test(h)) return 'makro ve faiz başlıkları';
  return 'yeni bir katalizör başlığı';
}

function dataStateReplyTr(intent: CuprumIntent, dataState: CuprumDataState): string {
  if (dataState === 'loading') {
    if (intent === 'spark') return 'Hâlâ ısınıyorum. Teller yarım kalmış düşüncelerle dolu.';
    if (intent === 'weight') return 'Teller sessiz. Sessizliği dinliyorum.';
    if (intent === 'change') return 'Henüz yeni bir şey yok. Teller hâlâ sıcak.';
    return 'Teller hâlâ sıcak. Bir hareket var ama adını koymamış.';
  }
  if (dataState === 'error') {
    if (intent === 'spark') return 'Biraz zayıf. Tellerde bir şey sustu.';
    if (intent === 'change') return 'İpin ucunu kaçırdım. Sessizliği dinliyorum.';
    return 'Teller sustu. Sessizliği dinliyorum.';
  }
  if (intent === 'spark') return 'Sessiz. Ama bakır şeyim; beklemekte iyiyizdir.';
  if (intent === 'change') return 'Pano soğuk. Değişen bir şey yok, uydurmayacağım.';
  return 'Pano soğuk. Yine de dinliyorum.';
}

function balanceSentenceTr(ctx: CuprumVoiceContext, briefing: CuprumBriefing): string | null {
  if (ctx.riskCount === 0 && ctx.opportunityCount === 0) return null;
  if (ctx.riskCount > ctx.opportunityCount) {
    const knot = briefing.risks[0] ?? 'henüz adını koyamadığım gevşek bir ip';
    return `Bugün kapıdan çok düğüm var. ${capitalizeTr(knot)}.`;
  }
  if (ctx.opportunityCount > ctx.riskCount) {
    const door = briefing.opportunities[0] ?? 'küçük bir kapı hâlâ açık';
    return `Kapılar ağır basıyor. ${capitalizeTr(door)}.`;
  }
  return 'Dengeli bir düğüm. Asıl ısıranlar bunlar olur.';
}

function composeReplyTr(
  intent: CuprumIntent,
  ctx: CuprumVoiceContext,
  runtime: CuprumVoiceRuntime,
): string {
  if (ctx.dataState !== 'ready') return dataStateReplyTr(intent, ctx.dataState);

  const b = ctx.briefing;
  const phrase = b.driver?.phrase ?? 'uğultu';

  switch (intent) {
    case 'spark': {
      const base = SPARK_BASE_TR[ctx.mood];
      if (!b.driver) return base;
      return `${base} ${capitalizeTr(phrase)} ${directionWord(b.driver.direction)}.`;
    }
    case 'sense': {
      const opening =
        ctx.mood === 'molten_bull'
          ? `${capitalizeTr(phrase)} tarafında bir akım var. Sıcak; daha fazla dişim olsa ısırırdım.`
          : ctx.mood === 'patina_bear'
            ? `${capitalizeTr(phrase)} ağır nefes alıyor. Ya sabır ya tuzak.`
            : `Hep ${phrase} duyuyorum. Yüksek değil, sadece inatçı.`;
      const balance = balanceSentenceTr(ctx, b);
      return balance ? `${opening} ${balance}` : opening;
    }
    case 'sense-more': {
      const direction = b.driver?.direction ?? 'unknown';
      const parts = [`${capitalizeTr(phrase)} izliyorum. ${DIRECTION_SENTENCES_TR[direction]}.`];
      if (b.driver) parts.push(`${capitalizeTr(b.driver.trait)}.`);
      if (b.memory) parts.push(`${b.memory.phrase} ile kafiyeli duruyor.`);
      if (b.horizonPhrase) parts.push(`Duyduğum her şey ${b.horizonPhrase} için.`);
      if (b.biasWarning) parts.push('Havada küçük bir dipnot var.');
      return joinWithin(parts);
    }
    case 'sense-worry': {
      if (ctx.cuprumDaily?.worry_reply) return joinWithin([ctx.cuprumDaily.worry_reply]);
      const knot = b.risks[0] ? `${capitalizeTr(b.risks[0])}.` : '';
      const stressNote =
        b.volStress?.regime === 'HIGH_STRESS'
          ? 'Fırtına göstergesi yüksek; boyutu küçük tut.'
          : b.catalyst?.contrarianCaution
            ? 'Herkes tek yöne yığılmış; sert dönüş çağırır.'
            : '';
      if (ctx.confidence === 'high') {
        const parts = ['Açıkça söyleyeyim: metal eğiliyor, söz vermiyor.'];
        if (knot) parts.push(knot);
        if (stressNote) parts.push(stressNote);
        if (b.anomaly) parts.push('Göstergelerden biri ritim dışı yanıp sönüyor.');
        if (b.biasWarning) parts.push('Bir de dipnot var havada.');
        return joinWithin(parts);
      }
      if (ctx.confidence === 'low') {
        const stale =
          b.freshness === 'stale' ? 'Teller biraz bayat; bunu gevşek tutuyorum.' : '';
        return joinWithin(
          [
            'Fısıldayarak söylerim. Teller hâlâ karar veriyor, sözünü kesmem.',
            stressNote || stale,
          ].filter(Boolean),
        );
      }
      return joinWithin(
        [
          'Tek gözüm açık söylerim. Metal eğiliyor, hangi yöne düşeceğini seçmedi.',
          knot,
          stressNote,
        ].filter(Boolean),
      );
    }
    case 'weight': {
      if (b.driver?.phrase === 'kâğıt rüzgârı') {
        return 'Dolar pencereye tıklayıp duruyor. Kapıyı açmamaya çalışıyorum.';
      }
      if (ctx.riskCount > ctx.opportunityCount) {
        return `${capitalizeTr(phrase)} içinde bir şey kapıya yaslanmış. Menteşeleri duyuyorum.`;
      }
      if (ctx.opportunityCount > ctx.riskCount) {
        const door = b.opportunities[0] ?? 'küçük bir kapı hâlâ açık';
        return `Kapılar ağır basıyor. ${capitalizeTr(door)}. Gözüm menteşelerde.`;
      }
      if (ctx.riskCount > 0 || ctx.opportunityCount > 0) {
        return 'Dengeli bir düğüm. Asıl ısıranlar bunlar olur.';
      }
      return `Bugün gösterecek bir düğüm yok. Yalnızca ${phrase} uğulduyor.`;
    }
    case 'weight-change': {
      if (ctx.confidence === 'low') {
        return 'Bir sonraki fısıltıdan sonra sor. Teller durulmadan tahmin etmem.';
      }
      return `Daha sakin bir ${phrase} iyi gelirdi. Ya da daha gürültülü; yeter ki yokmuş gibi davranmasın.`;
    }
    case 'change': {
      if (runtime.freshData) {
        let speech = `Son baktığından beri rüzgâr döndü. Dikkatim ${phrase} tarafına kaydı.`;
        if (b.anomaly) speech += ' Bir gösterge ritim dışı.';
        if (b.freshness === 'stale') speech += ' Teller biraz bayat; gevşek tutuyorum.';
        return `${speech} Bu kadar hızlı fikir değiştiren havaya güvenmem.`;
      }
      if (b.freshness === 'stale') {
        return 'Teller biraz bayat. Değişen bir şey yok; bunu kehanet diye süslemem.';
      }
      return `Tellerde yeni bir şey yok. Hâlâ ${phrase} peşindeyim.`;
    }
    case 'driver-detail': {
      const parts = [`En yüksek ses ${phrase}; dürüst olmayı seçerim.`];
      if (b.driver) parts.push(`${capitalizeTr(b.driver.trait)}.`);
      if (b.driver) parts.push(`${DIRECTION_SENTENCES_TR[b.driver.direction]}.`);
      if (b.secondary) {
        parts.push(`Hemen arkasında ${b.secondary.phrase} da ${directionWord(b.secondary.direction)}.`);
      }
      if (b.risks[0]) parts.push(`En yakın düğüm: ${b.risks[0]}.`);
      return joinWithin(parts);
    }
    case 'drivers': {
      const cast = b.drivers;
      if (cast.length === 0) {
        return 'Henüz adını koyacak kadar yüksek bir ses yok. Yalnızca uğultu.';
      }
      const [lead, second, third] = cast;
      const parts = [
        `En yüksek ses ${lead.phrase}: duyduğumun ${lead.share}, ${directionWord(lead.direction)}.`,
      ];
      if (second) {
        parts.push(
          `${capitalizeTr(second.phrase)} hemen arkasında, ${second.loudness === 'quiet' ? 'daha kısık ama uyanık' : 'neredeyse aynı gürlükte'}.`,
        );
      }
      if (third) {
        parts.push(`Ardından ${third.phrase}, ${third.share}, ${directionWord(third.direction)}.`);
      }
      return joinWithin(parts);
    }
    case 'driver-outlook': {
      if (ctx.cuprumDaily?.outlook_reply) return joinWithin([ctx.cuprumDaily.outlook_reply]);
      const cast = b.drivers;
      if (cast.length === 0) {
        return 'Yalnızca bu pencereyi görüyorum, içinde yüksek ses yok. Pano konuşunca yine sor.';
      }
      const [lead, second] = cast;
      const parts = [
        `${capitalizeTr(lead.phrase)} hâlâ en yüksek ses, hâlâ ${directionWord(lead.direction)}.`,
        'Bu bir söz değil; yalnızca yönün şu an gösterdiği şey.',
      ];
      if (second) parts.splice(1, 0, `${capitalizeTr(second.phrase)} de ${directionWord(second.direction)}.`);
      return joinWithin(parts);
    }
    case 'memory-why': {
      if (!b.memory) {
        return 'Henüz gösterecek eski bir gün yok. Pano hâlâ anı biriktiriyor.';
      }
      let speech = `${capitalizeTr(b.memory.phrase)} bugünle kafiyeli duruyor. Hafıza mı, uyarı mı, bilmiyorum.`;
      const older = b.memories[1];
      if (older) speech += ` Bir ${localeLower(older, 'tr')} seansı da öyle.`;
      return `${speech} Pano sayılarla değil, örüntülerle hatırlar.`;
    }
    case 'risk': {
      const knot = b.risks[0] ?? 'henüz adını koyamadığım gevşek bir ip';
      return `Elimin hep takıldığı düğüm şu: ${knot}. Buna uyarı demem; sağlam tutan bir düğüm derim.`;
    }
    case 'opportunity': {
      const door = b.opportunities[0] ?? 'küçük bir kapı hâlâ açık';
      return `Görüp durduğum kapı şu: ${door}. Seni içinden itecek değilim.`;
    }
    case 'board-read': {
      if (ctx.cuprumDaily?.board_read_reply) return joinWithin([ctx.cuprumDaily.board_read_reply]);
      const reading = b.synthesis ?? 'pano uğulduyor ve dinlememi istiyor';
      return `Pano şöyle okunuyor: ${reading}. Kullandığı sayıları görmem; yalnızca biçimini hissederim.`;
    }
    case 'wires': {
      if (ctx.cuprumDaily?.drivers_reply) return joinWithin([ctx.cuprumDaily.drivers_reply]);
      const cast = b.drivers;
      if (cast.length === 0) {
        return 'Teller şu an sessiz. Teraziyi oynatacak kadar sert çeken bir şey yok.';
      }
      const [lead, second, third] = cast;
      if (ctx.mood === 'molten_bull') {
        const parts = [
          `${lead.label} şu an ateşin ${fmtPctTr(lead.weightPct)} kadarını yutuyor, ${directionWord(lead.direction)}.`,
        ];
        if (second) parts.push(`Arkasında ${second.label} ${fmtPctTr(second.weightPct)} alıyor.`);
        if (third) parts.push(`${third.label} ise ${fmtPctTr(third.weightPct)}. Isı buradan geliyor.`);
        return joinWithin(parts);
      }
      if (ctx.mood === 'patina_bear') {
        const parts = [
          `Baş ağrımın ${fmtPctTr(lead.weightPct)} kadarı ${lead.label}. Ağır nem gibi ${directionWord(lead.direction)}.`,
        ];
        if (second) parts.push(`${fmtPctTr(second.weightPct)} kadarı da ${second.label}.`);
        if (third) parts.push(`Ve ${fmtPctTr(third.weightPct)} ${third.label}. Eklemlerimi yoruyor.`);
        return joinWithin(parts);
      }
      const parts = [
        `Tellerde net sayılar uğulduyor: ${lead.label} model odağının ${fmtPctTr(lead.weightPct)} kadarını tutuyor.`,
      ];
      if (second) parts.push(`${second.label} ${fmtPctTr(second.weightPct)} ile izliyor.`);
      if (third) parts.push(`${third.label} ise ${fmtPctTr(third.weightPct)} seviyesinde. Terazi dengede.`);
      return joinWithin(parts);
    }
    case 'long-term': {
      if (ctx.cuprumDaily?.long_term_reply) return joinWithin([ctx.cuprumDaily.long_term_reply]);
      const lt = b.longTerm;
      if (!lt) {
        return 'Beş günlük uğultuyu duyuyorum ama uzun yapısal gelgit henüz tellerime ulaşmadı.';
      }
      const bearCount = Object.values(lt.stances).filter((s) => s === 'BEARISH').length;
      const bullCount = Object.values(lt.stances).filter((s) => s === 'BULLISH').length;
      const activeText = formatListTr(lt.activeHorizons) || 'komite';
      const tideLine =
        bearCount > bullCount
          ? `Beş günlük parazitin altında uzun gelgit ${activeText} boyunca serin tarafa eğiliyor.`
          : bullCount > bearCount
            ? `Yüzeyin altında yapısal komite ${activeText} boyunca sıcak tarafa eğiliyor.`
            : 'Uzun vadelerde komite çoğunlukla sabırlı bir Bekleme Bölgesi içinde.';
      const parts = [tideLine];
      if (lt.holdHorizons.length > 0 && lt.activeHorizons.length > 0) {
        parts.push(`${lt.holdHorizons.join(', ')} Bekleme Bölgesi’nde kalıyor.`);
      }
      if (lt.topDriver) {
        parts.push(`Asıl dümeni ${cleanFeatureLabelTr(lt.topDriver, lt.topDriver)} çeviriyor.`);
      }
      return joinWithin(parts);
    }
    case 'catalyst': {
      if (ctx.cuprumDaily?.catalyst_reply) return joinWithin([ctx.cuprumDaily.catalyst_reply]);
      const cat = b.catalyst;
      if (!cat) {
        return 'Katalizör telleri bende hâlâ sessiz. Fiziksel maden veya stok şoku işaretlenmedi.';
      }
      const parts: string[] = [];
      if (cat.exhaustionWarning) {
        parts.push('Arz kesintisi manşetleri kalabalıklaştı; geç haberler düz gitmez, ters köşe yapar.');
      } else if (cat.clusterLabel) {
        const lean =
          cat.clusterDirection === 'BULLISH'
            ? 'metali destekliyor'
            : cat.clusterDirection === 'BEARISH'
              ? 'talebi baskılıyor'
              : 'iki yöne de çekiyor';
        parts.push(`Radar ${clusterPhraseTr(cat.clusterLabel)} yakalıyor; ${lean}.`);
      } else if (cat.headlineRegime === 'NARRATIVE_SHIFT') {
        parts.push('Yayın dili sert biçimde yön değiştirdi; kısa vade salınım riski arttı.');
      } else {
        parts.push('Fiziksel hat çoğunlukla sakin; tek bir şok yerine dağınık konuşma var.');
      }
      if (cat.contrarianCaution || cat.exhaustionWarning) {
        parts.push('Pozisyonlanma kalabalık görünüyor; haberi sat dönüşü gelebilir.');
      } else if (b.volStress?.regime === 'HIGH_STRESS' || cat.volatilityRiskTier === 'HIGH') {
        parts.push('Kısa vade fırtına basıncı yüksek; boyutu ölçülü tut.');
      }
      return joinWithin(parts);
    }
    default:
      return 'Buradayım. Dinliyorum.';
  }
}

function resolveBearStage(runtime?: CuprumRuntime): CuprumBearExhaustionStage {
  const streak = runtime?.storyStreak ?? 0;
  if (streak === 3) return 'reluctant';
  if (streak === 4) return 'irritated';
  if (streak === 5) return 'overwhelmed';
  if (streak === 6) return 'drained';
  if (streak >= 7) return runtime?.lastChoiceId === 'bear-sleep-poke' ? 'asleep_poked' : 'asleep';
  return 'normal';
}

function currentStoryTr(ctx: CuprumContext, runtime: CuprumRuntime): CuprumStory | null {
  const told = runtime.storiesTold ?? 0;
  if (ctx.mood === 'molten_bull' && told >= 3) {
    return BULL_HEATED_STORIES_TR[(told - 3) % BULL_HEATED_STORIES_TR.length] ?? null;
  }
  if (ctx.mood === 'tempered_neutral' && told > STORIES_TR.length) return null;
  const index = Math.max(0, told - 1);
  return STORIES_TR[index % STORIES_TR.length] ?? null;
}

const C_ANOTHER = (): CuprumChoice => ({
  id: 'story-installment',
  label: 'Bir tane daha anlat.',
  next: 'story',
  effect: 'curious',
  advanceStory: true,
});
const C_ASK_AGAIN = (): CuprumChoice => ({
  id: 'ask-again',
  label: 'Başka bir şey sorayım.',
  next: 'root',
});
const C_TELL_STORY = (): CuprumChoice => ({
  id: 'tell-story',
  label: 'Bana bir hikâye anlat.',
  next: 'story',
});
const C_LEAVE = (): CuprumChoice => ({ id: 'leave', label: 'Gitmem gerek.', close: true });
const CLOSING_TR = (): CuprumChoice[] => [C_ASK_AGAIN(), C_TELL_STORY(), C_LEAVE()];

function resolveNodeTr(
  nodeId: string,
  ctx: CuprumContext,
  runtime: CuprumRuntime,
): ResolvedCuprumNode | null {
  // Never leak English cuprumDaily / memoryNotes overrides into Turkish mode;
  // only honor them when marked `cuprumDailyLocalized` (from translations.tr).
  const trCtx: CuprumContext = ctx.cuprumDailyLocalized
    ? ctx
    : {
        ...ctx,
        cuprumDaily: null,
        memoryNotes: null,
      };

  if (nodeId.startsWith('memory:')) {
    const dateKey = nodeId.slice('memory:'.length).trim();
    const localizedNote = trCtx.memoryNotes?.[dateKey]?.trim();
    if (localizedNote) {
      return {
        id: nodeId,
        speech: joinWithin([localizedNote]),
        action: `Ocak hafızasında ${dateKey} izini sürüyor.`,
        choices: [
          { id: 'mem-drivers', label: 'Tellerini neler çekiyor?', next: 'drivers', effect: 'curious' },
          { id: 'mem-catalyst', label: 'Radarda şok var mı?', next: 'catalyst', effect: 'curious' },
          { id: 'mem-back', label: 'Geri', next: 'root' },
        ],
      };
    }
    const series = trCtx.attentionSeries ?? [];
    const point = series.find((p) => p.date === dateKey);
    const avg =
      series.length > 0
        ? series.reduce(
            (s, p) => s + (typeof p.weight === 'number' && Number.isFinite(p.weight) ? p.weight : 0),
            0,
          ) / series.length
        : 0;
    const mult =
      point && avg > 0 && typeof point.weight === 'number'
        ? formatNumber('tr', point.weight / avg, 2, { useGrouping: false })
        : null;
    const topDriver = trCtx.signalLabel
      ? cleanFeatureLabelTr(trCtx.signalLabel, trCtx.signalLabel)
      : 'çekirdek bakır bobinlerim';
    const speech = mult
      ? `${dateKey} tarihinde tellerim ${topDriver} etrafında normalden ${mult}× daha fazla oyalandı. Bu, nedensellik kanıtı değil; dikkat odağımın yoğunlaştığı bir seans.`
      : `${dateKey} gününü ocağın yakınında tuttum çünkü bant ${topDriver} etrafında kıpırdadı. Henüz hazır bir not yok; bunu bir odak işareti say.`;
    return {
      id: nodeId,
      speech: joinWithin([speech]),
      action: `Ocak hafızasında ${dateKey} izini sürüyor.`,
      choices: [
        { id: 'mem-drivers', label: 'Tellerini neler çekiyor?', next: 'drivers', effect: 'curious' },
        { id: 'mem-catalyst', label: 'Radarda şok var mı?', next: 'catalyst', effect: 'curious' },
        { id: 'mem-back', label: 'Geri', next: 'root' },
      ],
    };
  }

  switch (nodeId) {
    case 'root': {
      let speech: string;
      if (trCtx.dataState === 'loading') speech = 'Teller hâlâ sıcak. Bir an ver.';
      else if (trCtx.dataState === 'error') speech = 'İpin ucunu bir anlığına kaçırdım. Yine de yanımda otur.';
      else if (trCtx.dataState === 'empty') speech = 'Pano sessiz. Yine de buradayım.';
      else if (runtime.turn === 0 && trCtx.cuprumDaily?.greeting) {
        speech = joinWithin([trCtx.cuprumDaily.greeting]);
      } else if (runtime.freshData && runtime.turn === 0) {
        speech = 'Son baktığından beri rüzgâr döndü. Ne anlama geldiğine hâlâ karar veriyorum.';
      } else if (runtime.turn > 0) {
        speech = runtime.bond >= 5 ? BOND_RETURN_LINES_TR[trCtx.mood] : RETURN_LINES_TR[trCtx.mood];
      } else {
        speech = runtime.bond >= 5 ? BOND_GREETINGS_TR[trCtx.mood] : GREETINGS_TR[trCtx.mood];
      }
      const action =
        runtime.turn > 0
          ? trCtx.mood === 'molten_bull'
            ? 'Sırtında kıvılcımlar dans ediyor; sıradaki sorunu bekliyor.'
            : trCtx.mood === 'patina_bear'
              ? 'Gözlerini yavaşça kırpıp sessiz bir sabırla bekliyor.'
              : 'Göğsündeki kor bir kez atıp dinlemeye geçiyor.'
          : null;
      return {
        id: 'root',
        speech,
        action,
        choices: [
          { id: 'root-wires', label: 'Tellerini neler çekiyor?', next: 'wires', effect: 'curious' },
          { id: 'root-spark', label: 'Bugün kıvılcımın nasıl?', next: 'spark', effect: 'curious' },
          { id: 'root-sense', label: 'Dışarıda ne hissediyorsun?', next: 'sense', effect: 'curious' },
          { id: 'root-story', label: 'Bilmediğim bir şey anlat.', next: 'story', effect: 'curious' },
        ],
      };
    }
    case 'wires':
      return {
        id: 'wires',
        speech: composeReplyTr('wires', trCtx, runtime),
        action:
          trCtx.mood === 'molten_bull'
            ? 'Ağırlıkları sayarken omuzlarında kıvılcımlar çıtırdıyor.'
            : trCtx.mood === 'patina_bear'
              ? 'Tellerin sürekli çekmesinden yorulmuş, şakaklarını ovuşturuyor.'
              : 'Her bobindeki gerilimi ölçer gibi başını eğiyor.',
        choices: [
          { id: 'wires-worry', label: 'Endişelenmeli miyim?', next: 'sense-worry', effect: 'curious' },
          { id: 'wires-long-term', label: 'Uzun gelgitte ne var?', next: 'long-term', effect: 'curious' },
          C_LEAVE(),
        ],
      };
    case 'spark':
      return {
        id: 'spark',
        speech: composeReplyTr('spark', trCtx, runtime),
        action: trCtx.dataState === 'ready' ? SPARK_ACTIONS_TR[trCtx.mood] : null,
        choices: [
          { id: 'spark-weight', label: 'İçine ne oturuyor?', next: 'spark-weight', effect: 'curious' },
          { id: 'spark-help', label: 'Yardım edebilir miyim?', next: 'spark-help', effect: 'warm' },
          { id: 'spark-tease', label: 'Biraz abartıyorsun.', next: 'spark-tease', effect: 'tease' },
        ],
      };
    case 'spark-weight':
      return {
        id: 'spark-weight',
        speech: composeReplyTr('weight', trCtx, runtime),
        action: 'Bıyıkları göremediğin bir şeye seğiriyor.',
        choices: [
          { id: 'weight-warning', label: 'Bu bir uyarı mı?', next: 'weight-warning', effect: 'curious' },
          { id: 'weight-change', label: 'Fikrini ne değiştirir?', next: 'weight-change', effect: 'curious' },
          C_ASK_AGAIN(),
        ],
      };
    case 'weight-warning': {
      const base = 'Hayır. Küçük bir hayvandan hava durumu raporu. Uyarıların dipnotu olur.';
      const speech =
        trCtx.confidence === 'high'
          ? `${base} Emin olsam daha gür söylerdim.`
          : trCtx.confidence === 'low'
            ? `${base} Üstelik bu hâlâ kokluyor.`
            : base;
      return {
        id: 'weight-warning',
        speech,
        action: 'Kolları olmamasına rağmen kollarını kavuşturuyor.',
        choices: [
          { id: 'warning-soft', label: 'Makul.', next: 'warning-soft', effect: 'warm' },
          { id: 'warning-flirt', label: 'Hava raporunu sevdim.', next: 'warning-flirt', effect: 'warm' },
          C_LEAVE(),
        ],
      };
    }
    case 'warning-soft':
      return {
        id: 'warning-soft',
        speech: 'İyi. Seninle konuşmak panodan çok daha kolay.',
        action: null,
        choices: CLOSING_TR(),
      };
    case 'warning-flirt':
      return {
        id: 'warning-flirt',
        speech: 'Dikkat et. İltifatlar iletkenliğimi artırıyor.',
        action: null,
        choices: CLOSING_TR(),
      };
    case 'weight-change':
      return {
        id: 'weight-change',
        speech: composeReplyTr('weight-change', trCtx, runtime),
        action: null,
        choices: [
          { id: 'change-now', label: 'Ne değişti?', next: 'change', effect: 'curious' },
          { id: 'change-sense', label: 'Dışarıda ne hissediyorsun?', next: 'sense', effect: 'curious' },
          C_LEAVE(),
        ],
      };
    case 'spark-help':
      return {
        id: 'spark-help',
        speech: 'Biraz kal. Bu bile yardım sayılır.',
        action: 'Çok hafifçe sana doğru eğiliyor.',
        choices: [
          { id: 'help-stay', label: 'Biraz daha kalabilirim.', next: 'help-stay', effect: 'warm' },
          { id: 'help-joke', label: 'Memnun etmek kolaymış.', next: 'help-joke', effect: 'tease' },
          C_LEAVE(),
        ],
      };
    case 'help-stay':
      return {
        id: 'help-stay',
        speech: 'Güzel. Göğsümdeki çaydanlık küçük ama ikimize yeter.',
        action: null,
        choices: CLOSING_TR(),
      };
    case 'help-joke':
      return {
        id: 'help-joke',
        speech: 'Kolay mı? Çok eski ve titiz bir bakır yaratığım. Sadece hoş bir eşlikçisin.',
        action: null,
        choices: CLOSING_TR(),
      };
    case 'spark-tease':
      return {
        id: 'spark-tease',
        speech: 'Ben bir bakır ruhuyum. Dram, alaşımımın yarısı.',
        action: null,
        choices: [
          { id: 'tease-more', label: 'Diğer yarısı?', next: 'tease-more', effect: 'tease' },
          { id: 'tease-soft', label: 'Sadece takılıyorum.', next: 'tease-soft', effect: 'warm' },
          C_LEAVE(),
        ],
      };
    case 'tease-more':
      return {
        id: 'tease-more',
        speech: 'İyi zevk. Kararmayan tek parçam o.',
        action: null,
        choices: CLOSING_TR(),
      };
    case 'tease-soft':
      return {
        id: 'tease-soft',
        speech: 'Biliyorum. Bıraksaydın paslanırdım.',
        action: null,
        choices: CLOSING_TR(),
      };
    case 'sense':
      return {
        id: 'sense',
        speech: composeReplyTr('sense', trCtx, runtime),
        action: 'Gözlerini kapatıp zeminden dinler gibi başını eğiyor.',
        choices: [
          { id: 'sense-more', label: 'Biraz daha anlat.', next: 'sense-more', effect: 'curious' },
          { id: 'sense-worry', label: 'Endişelenmeli miyim?', next: 'sense-worry', effect: 'curious' },
          trCtx.dataState !== 'ready'
            ? C_ASK_AGAIN()
            : trCtx.briefing.drivers.length > 0
              ? { id: 'sense-drivers', label: 'Tellerde neler var?', next: 'drivers', effect: 'curious' }
              : { id: 'sense-catalyst', label: 'Radarda şok var mı?', next: 'catalyst', effect: 'curious' },
        ],
      };
    case 'drivers':
      return {
        id: 'drivers',
        speech: composeReplyTr('drivers', trCtx, runtime),
        action: 'Başını yavaşça çevirip panonun bir köşesini, sonra öbürünü dinliyor.',
        choices: [
          { id: 'drivers-hold', label: 'Böyle sürer mi?', next: 'driver-outlook', effect: 'curious' },
          { id: 'drivers-loudest', label: 'En gür ses hangisi?', next: 'driver-detail', effect: 'curious' },
          C_LEAVE(),
        ],
      };
    case 'driver-outlook':
      return {
        id: 'driver-outlook',
        speech: composeReplyTr('driver-outlook', trCtx, runtime),
        action: 'Kendi nabzını dinler gibi göğsündeki kor duruluyor.',
        choices: [
          { id: 'outlook-worry', label: 'Endişelenmeli miyim?', next: 'sense-worry', effect: 'curious' },
          { id: 'outlook-change', label: 'Ne değişti?', next: 'change', effect: 'curious' },
          C_LEAVE(),
        ],
      };
    case 'sense-more':
      return {
        id: 'sense-more',
        speech: composeReplyTr('sense-more', trCtx, runtime),
        action: null,
        choices: [
          trCtx.dataState !== 'ready'
            ? C_ASK_AGAIN()
            : trCtx.briefing.memory
              ? { id: 'more-memory', label: 'Neden o eski gün?', next: 'memory-why', effect: 'curious' }
              : { id: 'more-driver', label: 'Gevşek ip nerede?', next: 'driver-detail', effect: 'curious' },
          { id: 'more-worry', label: 'Endişelenmeli miyim?', next: 'sense-worry', effect: 'curious' },
          C_LEAVE(),
        ],
      };
    case 'sense-worry':
      return {
        id: 'sense-worry',
        speech: composeReplyTr('sense-worry', trCtx, runtime),
        action: null,
        choices: [
          { id: 'worry-ok', label: 'Haklısın.', next: 'worry-ok', effect: 'warm' },
          { id: 'worry-tease', label: 'Pek rahatlatıcı değilsin.', next: 'worry-tease', effect: 'tease' },
          C_LEAVE(),
        ],
      };
    case 'sense-soft':
      return {
        id: 'sense-soft',
        speech: 'Gizem dediğin, henüz adını koymadığım hava durumu.',
        action: null,
        choices: CLOSING_TR(),
      };
    case 'worry-ok':
      return {
        id: 'worry-ok',
        speech: 'Dengeli olmak en sevdiğim sıcaklık.',
        action: null,
        choices: CLOSING_TR(),
      };
    case 'worry-tease':
      return {
        id: 'worry-tease',
        speech: 'Rahatlatmaya çalışmıyorum, dürüst olmaya çalışıyorum. Sevimli kısım ikram.',
        action: null,
        choices: CLOSING_TR(),
      };
    case 'driver-detail':
      return {
        id: 'driver-detail',
        speech: composeReplyTr('driver-detail', trCtx, runtime),
        action: 'Kuyruğunu panonun aslında olmayan bir köşesine doğru savuruyor.',
        choices: [
          { id: 'driver-risk', label: 'Seni ne endişelendiriyor?', next: 'risk', effect: 'curious' },
          { id: 'driver-door', label: 'Ne açılıyor?', next: 'opportunity', effect: 'curious' },
          { id: 'driver-read', label: 'Pano ne diyor?', next: 'board-read', effect: 'curious' },
        ],
      };
    case 'board-read':
      return {
        id: 'board-read',
        speech: composeReplyTr('board-read', trCtx, runtime),
        action: 'Gözleri küçük bir yazı okur gibi panoda geziniyor.',
        choices: [
          { id: 'read-worry', label: 'Endişelenmeli miyim?', next: 'sense-worry', effect: 'curious' },
          { id: 'read-long-term', label: 'Uzun gelgitte ne var?', next: 'long-term', effect: 'curious' },
          { id: 'read-catalyst', label: 'Radarda şok var mı?', next: 'catalyst', effect: 'curious' },
        ],
      };
    case 'long-term':
      return {
        id: 'long-term',
        speech: composeReplyTr('long-term', trCtx, runtime),
        action: 'Bakışları günlük bandın altındaki derin ufuk çizgilerine kısılıyor.',
        choices: [
          { id: 'lt-catalyst', label: 'Radarda şok var mı?', next: 'catalyst', effect: 'curious' },
          { id: 'lt-worry', label: 'Endişelenmeli miyim?', next: 'sense-worry', effect: 'curious' },
          C_LEAVE(),
        ],
      };
    case 'catalyst':
      return {
        id: 'catalyst',
        speech: composeReplyTr('catalyst', trCtx, runtime),
        action: 'Bir kulağını fiziksel izabe ve liman hatlarına kabartıyor.',
        choices: [
          { id: 'cat-long-term', label: 'Uzun gelgitte ne var?', next: 'long-term', effect: 'curious' },
          { id: 'cat-worry', label: 'Endişelenmeli miyim?', next: 'sense-worry', effect: 'curious' },
          C_LEAVE(),
        ],
      };
    case 'change':
      return {
        id: 'change',
        speech: composeReplyTr('change', trCtx, runtime),
        action: 'Önce bir kulağını pencereye çeviriyor, sonra diğerini.',
        choices: [
          { id: 'change-sense', label: 'Dışarıda ne hissediyorsun?', next: 'sense', effect: 'curious' },
          C_ASK_AGAIN(),
          C_LEAVE(),
        ],
      };
    case 'memory-why':
      return {
        id: 'memory-why',
        speech: composeReplyTr('memory-why', trCtx, runtime),
        action: 'Patinasının altından ince yeşil bir ışık geçiyor.',
        choices: [
          { id: 'memory-driver', label: 'En gür ses hangisi?', next: 'driver-detail', effect: 'curious' },
          { id: 'memory-soft', label: 'Çok gizemli konuşuyorsun.', next: 'sense-soft', effect: 'tease' },
          C_LEAVE(),
        ],
      };
    case 'risk':
      return {
        id: 'risk',
        speech: composeReplyTr('risk', trCtx, runtime),
        action: 'Bir pençesini cama tek bir kez vuruyor.',
        choices: [
          { id: 'risk-change', label: 'Ne değişti?', next: 'change', effect: 'curious' },
          { id: 'risk-worry', label: 'Endişelenmeli miyim?', next: 'sense-worry', effect: 'curious' },
          C_LEAVE(),
        ],
      };
    case 'opportunity':
      return {
        id: 'opportunity',
        speech: composeReplyTr('opportunity', trCtx, runtime),
        action: 'Kaburgalarının ardında küçük bir kor parlıyor.',
        choices: [
          { id: 'door-change', label: 'Ne değişti?', next: 'change', effect: 'curious' },
          { id: 'door-worry', label: 'Endişelenmeli miyim?', next: 'sense-worry', effect: 'curious' },
          C_LEAVE(),
        ],
      };
    case 'story': {
      const stage = trCtx.mood === 'patina_bear' ? resolveBearStage(runtime) : 'normal';
      const told = runtime.storiesTold ?? 0;
      const story = currentStoryTr(trCtx, runtime);
      const speech =
        stage !== 'normal'
          ? BEAR_EXHAUSTION_SPEECH_TR[stage]
          : story
            ? story.text
            : STORIES_DONE_LINE_TR;
      const action =
        stage !== 'normal'
          ? BEAR_EXHAUSTION_ACTION_TR[stage]
          : trCtx.mood === 'molten_bull' && told >= 3
            ? (BULL_HEAT_ACTIONS_TR[Math.min(told - 3, BULL_HEAT_ACTIONS_TR.length - 1)] ??
              BULL_HEAT_ACTIONS_TR[0])
            : 'Göğsündeki kor dinleyen bir kızıla kısılıyor.';
      const choices: CuprumChoice[] =
        stage === 'asleep' || stage === 'asleep_poked'
          ? [
              { id: 'bear-sleep-tuck', label: '[Üstünü ört] İyi dinlen küçük.', close: true, effect: 'warm' },
              { id: 'bear-sleep-quiet', label: '[Sessizce çekil] Uyu.', close: true },
              { id: 'bear-sleep-poke', label: '[Hafifçe dürt] ...Cuprum?', next: 'story', effect: 'tease' },
            ]
          : trCtx.mood === 'tempered_neutral' && !story
            ? [C_ASK_AGAIN(), C_TELL_STORY(), C_LEAVE()]
            : [
                C_ANOTHER(),
                { id: 'story-why', label: 'Neden o?', next: 'story-why', effect: 'curious' },
                C_LEAVE(),
              ];
      return { id: 'story', speech, action, choices };
    }
    case 'story-why':
      return {
        id: 'story-why',
        speech:
          currentStoryTr(trCtx, runtime)?.reflection ??
          'Anlatacak başka bir açıklama kalmadı. Hepsini söyledim, hepsini hatırlıyorum.',
        action: null,
        choices: [C_ANOTHER(), C_ASK_AGAIN(), C_LEAVE()],
      };
    default:
      return null;
  }
}

export const CUPRUM_TR_PACK: CuprumLocalePack = {
  months: MONTHS_TR,
  sparkBase: SPARK_BASE_TR,
  directionWords: DIRECTION_WORDS_TR,
  directionSentences: DIRECTION_SENTENCES_TR,
  shareWords: SHARE_WORDS_TR,
  shareWhisper: 'bir fısıltı',
  cleanFeatureLabel: cleanFeatureLabelTr,
  signalPhrase: signalPhraseTr,
  riskClause: riskClauseTr,
  opportunityClause: opportunityClauseTr,
  safeTrait: safeTraitTr,
  synthesisClause: synthesisClauseTr,
  horizonPhrase: horizonPhraseTr,
  memoryPhrase: (month) => `bir ${localeLower(month, 'tr')} seansı`,
  directionFromFallback: () => 'uğulduyor',
  dataStateReply: dataStateReplyTr,
  balanceSentence: balanceSentenceTr,
  composeReply: composeReplyTr,
  synthesizeCommentary: (telemetry, mood, _stance, tftAnalysis) => {
    const synthesis =
      mood === 'molten_bull'
        ? 'Haftalık pencere yukarı eğilirken kırmızı metalde dengeli bir sıcaklık var.'
        : mood === 'patina_bear'
          ? 'Kısa vade baskısı hafifçe ağır basarken katot tepsisinin üzerinde serin bir hava esiyor.'
          : 'İki taraf da kenarı yoklarken ocak dengeli bir kor sıcaklığına oturuyor.';
    return {
      synthesis,
      xai_brief: tftAnalysis?.primary_horizon || 'haftalık vade nabzı',
      risks: telemetry.isStale ? ['Canlı tel senkronu seans saatinin gerisinde kalıyor.'] : [],
    };
  },
  stories: STORIES_TR,
  bullHeatedStories: BULL_HEATED_STORIES_TR,
  idleMoodLines: IDLE_MOOD_LINES_TR,
  idleGeneralLines: IDLE_GENERAL_LINES_TR,
  idleBondLines: IDLE_BOND_LINES_TR,
  idleDataLines: IDLE_DATA_LINES_TR,
  bearExhaustionSpeech: BEAR_EXHAUSTION_SPEECH_TR,
  bearExhaustionAction: BEAR_EXHAUSTION_ACTION_TR,
  resolveNode: resolveNodeTr,
  getIdleLineText: (id: string) => IDLE_TEXT_INDEX.get(id) ?? null,
};
