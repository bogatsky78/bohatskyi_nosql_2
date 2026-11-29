# Домашнє завдання 2. Семантичний пошук за науковими статтями

Пошуковик по анотаціях arXiv: 10 000 статей кодуються моделлю `allenai/specter2_base`, вектори лежать у Pinecone, а поверх них працюють семантичний пошук, фільтри за метаданими, пошук по чанках і гібридний пошук BM25 + вектори через RRF.

## Структура репозиторію

```
.
├── .env.example              # шаблон для PINECONE_API_KEY (.env у git не потрапляє)
├── .gitignore
├── requirements.txt          # перевірені версії, з якими проганялися всі скрипти
├── pyproject.toml, uv.lock   # те саме для uv
├── scripts/
│   ├── 01_prepare_data.py    # JSONL → data/arxiv_subset.parquet
│   ├── 02_embed.py           # specter2 → embeddings/embeddings.npy
│   ├── 03_load_to_pinecone.py
│   ├── 04_search.py
│   ├── 05_chunking.py
│   └── 06_hybrid_search.py
├── outputs/                  # повний вивід кожного скрипту
└── README.md
```

`data/`, `embeddings/`, `.env` і сирий `arxiv-metadata-oai-snapshot.json` внесені в `.gitignore`.

## Запуск з нуля

Потрібен Python 3.11+ (цього вимагає pandas 3). Відеокарта бажана, але не обов'язкова: на GPU ембеддинги 10 000 статей рахуються приблизно за хвилину, на CPU довше.

```bash
pip install -r requirements.txt          # або: uv sync
cp .env.example .env                     # і вписати PINECONE_API_KEY

kaggle datasets download -d Cornell-University/arxiv
unzip arxiv.zip                          # arxiv-metadata-oai-snapshot.json у корені проєкту

python scripts/01_prepare_data.py
python scripts/02_embed.py
python scripts/03_load_to_pinecone.py
python scripts/04_search.py
python scripts/05_chunking.py
python scripts/06_hybrid_search.py
```

Скрипти запускаються з кореня репозиторію, бо шляхи `data/...` і `embeddings/...` відносні. Перед здачею я прогнав усі шість підряд у новому віртуальному оточенні, створеному тільки з `requirements.txt`, після видалення `data/`, `embeddings/` і всіх індексів у Pinecone. Усі завершилися з кодом 0, їхній вивід лежить в `outputs/` і продубльований наприкінці цього файлу.

## Що я змінив відносно шаблону

**Версії бібліотек.** У `requirements.txt` із завдання змішані свіжі пакети (pandas 3.0.3, numpy 2.4.6, pyarrow 23.0.1) і старі (pinecone-client 4.1.0, sentence-transformers 3.0.1). Пакет `pinecone-client` перейменовано на `pinecone`, тож я взяв `pinecone==10.3.0`. API той самий: `Pinecone`, `ServerlessSpec`, `upsert`, `query`, `describe_index_stats` працюють так, як у шаблонному коді. sentence-transformers оновлено до 6.3.0, бо стара версія не дружить із сучасними transformers і torch. pandas, numpy і pyarrow залишились такими, як у завданні.

**Вибірка статей.** Шаблон бере перші 10 000 рядків файлу. Snapshot відсортований за arXiv id, тому всі ці 10 000 статей виявились 2007 року, і серед них лише 10 з основною категорією cs.LG. Фільтр «reinforcement learning за останні 5 років у cs.LG» на такій вибірці нічого не знайшов би. Тому `01_prepare_data.py` проходить увесь файл (3 269 967 статей) і бере з нього рівномірну випадкову вибірку reservoir sampling'ом з `seed=42`. Решта логіки (рік із першої версії, перша категорія як основна, формат авторів) не змінилася.

## Частина 1. Дані та вибір інструментів

### 1.1. Підготовка даних

З 3 269 967 статей snapshot'а жодна не відсіялась через порожню анотацію чи заголовок. У вибірці з 10 000 перші місця за категоріями займають cs.CV (507), cs.LG (474) і hep-ph (470). Роки розподілені так само, як в arXiv загалом: свіжих статей найбільше, за 2026 рік їх 1 029, а за 2017-й 412. Повний вивід у розділі «Виводи скриптів».

### 1.2. Вибір інструментів

**Pinecone, Qdrant і Chroma.** Pinecone є лише хмарним сервісом, код закритий. Поставити його на свій сервер не можна, для локальних тестів є тільки емулятор Pinecone Local (ще є BYOC, але це варіант для великих компаній). Індекс створюється через API, про масштабування і реплікацію дбає сам Pinecone, а платити треба за обсяг даних і за операції читання й запису. Qdrant відкритий (Apache 2.0, написаний на Rust). Його запускають у Docker або Kubernetes на власних серверах, є й хмарний Qdrant Cloud з безкоштовним кластером. У нього добре зроблені фільтри за payload прямо під час пошуку, квантизація і гібридний пошук через розріджені вектори. Chroma теж під Apache 2.0, але найчастіше її використовують як вбудовану бібліотеку: після `pip install chromadb` індекс працює всередині Python-процесу і зберігається на диск або в пам'ять. Клієнт-серверний режим і Chroma Cloud у неї теж є. Pinecone і Qdrant розраховані на великі індекси, а Chroma на мільйонних обсягах я б не брав. Для цього завдання Pinecone зручний тим, що нічого не треба розгортати. Qdrant має сенс, якщо дані не можна віддавати в чужу хмару або потрібно самому контролювати налаштування й витрати. Chroma підходить для прототипу в ноутбуці або невеликого RAG, де окремий сервер зайвий.

**Чому specter2_base, а не all-MiniLM-L6-v2.** Картка [allenai/specter2_base](https://huggingface.co/allenai/specter2_base) пише: *«SPECTER2 has been trained on over 6M triplets of scientific paper citations»* і *«Given the combination of title and abstract of a scientific paper or a short texual query, the model can be used to generate effective embeddings to be used in downstream applications»*. Формати задач, на яких навчали модель і адаптери: *«Classification, Regression, Proximity (Retrieval), Adhoc Search»*. Модель донавчена з SciBERT, тобто має словник, зібраний на наукових текстах, і бачила 6 мільйонів пар «стаття і стаття, яку вона цитує». Близькість у її просторі означає «ці статті, ймовірно, цитують одна одну», а для пошуку статей це саме те, що треба. all-MiniLM-L6-v2 — універсальна модель для речень загальної мови (384 виміри, вхід обрізається на 256 токенах). У наших даних медіана довжини «title [SEP] abstract» — 211 токенів, а 99-й перцентиль — 482, тобто MiniLM обрізала б хвіст у помітної частини анотацій. Наукову термінологію вона теж розбиває на дрібніші шматки слів, ніж SciBERT-словник.

**Метрика схожості в картці.** Прямо назви метрики в картці немає. Там є приклад коду: заголовок і анотація склеюються через `tokenizer.sep_token`, вхід обрізається до 512 токенів, а ембеддингом береться перший токен (`output.last_hidden_state[:, 0, :]`). У таблиці Direct Use модель proximity описана як «Encode papers as queries and candidates eg. Link Prediction, Nearest Neighbor Search». Сама SPECTER, від якої походить SPECTER2, навчалася з triplet margin loss на L2-відстані між ембеддингами. Оскільки ми нормалізуємо вектори, cosine, dot product і L2 дають однаковий порядок результатів (це видно в частині 3), і я створив індекс з `metric="cosine"`. Для індексу це важливо, бо метрика в Pinecone задається один раз при створенні і потім не змінюється.

### 1.3. Ембеддинги

`02_embed.py` склеює `title + " [SEP] " + abstract`, кодує батчами по 64 з `normalize_embeddings=True` і зберігає матрицю 10 000 × 768 в `embeddings/embeddings.npy`. Норма першого вектора — 1.000000.

**Чому для нормалізованих векторів cosine = dot product.** За означенням cos(a, b) = (a · b) / (‖a‖ · ‖b‖). Якщо ‖a‖ = ‖b‖ = 1, знаменник дорівнює одиниці, і лишається просто a · b. У `04_search.py` я перевірив це на всіх 10 000 векторах: найбільша різниця між cosine і dot становить 1.19e-07, тобто похибку округлення float32.

## Частина 2. Завантаження в Pinecone

`03_load_to_pinecone.py` створює serverless-індекс `arxiv-papers` (768 вимірів, cosine, AWS us-east-1; інших регіонів Starter не дає), якщо його ще немає, чекає, поки він стане ready, і заливає вектори батчами по 200 з прогрес-баром. Id має вигляд `paper_<номер рядка в parquet>`, тож за ним завжди можна дістати повну анотацію з parquet. Метадані: `arxiv_id`, `title`, `abstract` (перші 500 символів), `authors` (перші 200), `year` (int, щоб працювали `$gte`/`$lt`) і `category`. Після завантаження скрипт чекає, поки `describe_index_stats` покаже всі вектори, бо Pinecone оновлює статистику не миттєво. Результат: 10 000 векторів, 50 батчів приблизно за 70 секунд.

## Частина 3. Пошукові запити

**Чистий семантичний пошук.** На запит «teaching machines to recognize objects in pictures» модель повернула статті про розпізнавання об'єктів і документів на зображеннях: нейромережу для структури адміністративних документів, систему розпізнавання рукописів, модель «Eureka effect» у візуальному розпізнаванні. У запиті немає слів «recognition», «neural network» чи «image», і все одно знайдено статті саме з ними. Але видача не ідеальна: класичних статей про object detection чи ImageNet-класифікацію в топі немає, хоча cs.CV у вибірці найбільша категорія. Скоринги сидять у вузькому діапазоні 0.84–0.86, і модель погано розрізняє «трохи про зображення» і «саме про розпізнавання об'єктів».

**Пошук з фільтрами.** Запит «reinforcement learning agent learns a policy from rewards».

- A: `category = cs.LG` і `year >= 2022` (останні 5 років, рахуються від максимального року у вибірці). Під фільтр підпадає 335 статей. Усі п'ять результатів — свіжі RL-статті з cs.LG за 2022–2023 роки, скори 0.874–0.896.
- B: `year < 2015`, будь-яка категорія. Кандидатів 3 098. Тут з'являються math.OC (value iteration для MDP, KL-control) і nlin.AO (ітерована дилема в'язня), а скори нижчі: 0.836–0.872.

Спільних статей у A і B немає, але так і має бути: діапазони років не перетинаються. Важливіше, що без фільтра найкращі збіги розкидані по cs.RO, cs.AI, cs.CV і cs.LG, і лише одна з них (Human-Inspired Framework…) проходить фільтр A. Тобто фільтр A викидає релевантні статті з робототехніки та AI, бо основна категорія в них не cs.LG. Фільтр B показує, як ця тема виглядала до буму deep RL: тоді про неї писали в термінах MDP, value iteration і теорії ігор, і часто не в cs.

**Порівняння метрик на локальних ембеддингах.** Для запиту «teaching machines…» топ-5 за cosine, dot product і L2 збігаються повністю, разом із порядком. Pinecone з метрикою cosine повернув ту саму п'ятірку.

*Чи збігаються топ-5 для cosine і dot product і чому?* Так, бо всі вектори мають норму 1 (скрипт перевіряє: min = max = 1.000000), а тоді cosine і dot — це одне й те саме число. Різниця в 1e-07 — це похибка float32.

*Чи відрізняються результати для L2 і чому?* Значення інші (0.53–0.56 замість 0.84–0.86), але порядок той самий. Для одиничних векторів ‖a − b‖² = 2 − 2·cos(a, b), тож L2 монотонно спадає зі зростанням cosine. Скрипт перевіряє цю тотожність на всіх документах, найбільше відхилення — 5.66e-07.

*Що сталося б, якби ембеддинги не були нормалізовані?* Я перевірив це в `04_search.py` на 500 випадкових статтях: закодував їх і запит без нормалізації. Норми векторів specter2 коливаються від 13.71 до 19.10. Cosine нормує їх сам, тому його результат не зміниться. А dot product додає до схожості множник ‖a‖, і довші вектори отримують фору: у топ-5 за dot потрапили «Lie groups as 3-dimensional almost contact B-metric manifolds» (норма 18.72) і «Polynomial Equations: Theory and Practice» (18.00), які до запиту про розпізнавання образів стосунку не мають. З топ-5 cosine збіглася лише одна стаття. L2 постраждав менше (4 з 5 збігаються), але й він залежить від норм: ‖a − b‖² = ‖a‖² + ‖b‖² − 2a·b, тож документи з нормою, близькою до норми запиту, отримують перевагу незалежно від змісту.

## Частина 4. Chunking

На цих даних чанкінг майже не потрібен. З 10 000 текстів «title [SEP] abstract» довші за 512 токенів лише 63 (найдовший має 871 токен), тобто 0.6%. Але як вправа він показовий.

`05_chunking.py` бере 30 найдовших анотацій (301–365 слів) і розбиває їх двома способами:

- fixed-size: вікна по 60 слів з перекриттям 15 слів — 212 чанків, у середньому 57 слів;
- semantic: речення (розбиті регуляркою за `.`, `!`, `?` перед великою літерою чи цифрою) складаються в чанк, поки сума не перевищить 60 слів — 209 чанків, у середньому 44.8 слова, від 13 до 81.

Кожен чанк кодується окремо, без заголовка: якщо додати заголовок, усі чанки однієї статті злилися б в один напрям у просторі, і порівнювати стратегії не було б сенсу. Чанки лежать в індексах `arxiv-chunks-fixed` і `arxiv-chunks-semantic` з метаданими `arxiv_id`, `title`, `chunk_text`, `chunk_number`, `total_chunks`, `year` і `category`.

На всіх чотирьох тестових запитах (Mars-знімки і ML, теплова компонента гамма-сплеску, розпізнавання емоцій «in the wild», padding oracle attack на RSA) обидві стратегії ставлять на перше місце правильну статтю. Скори fixed трохи вищі (0.845 проти 0.829 для запиту про Mars), бо fixed-чанки в середньому довші і несуть більше контексту. Для запиту про Mars semantic поклав у топ-5 чотири чанки потрібної статті, а fixed — три, плюс шматки статей про орієнтацію Марса і про сонячні активні області.

*Яка стратегія дає більш осмислені чанки?* Semantic. Жоден її чанк не починається посеред речення, а з трьох, що закінчуються не крапкою, усі три — це анотації, які закінчуються позначкою «(Abridged)». У fixed посеред речення починаються 83% чанків і стільки ж обривається. Приклад зі статті про протопланетні диски: fixed-чанк №1 починається словами «remain fixed at the center of the inertial reference frame», тобто без підмета. Semantic-чанк №1 починається з «In the other, stellar motion is handled properly…» і містить цілу думку. Зворотний бік — нерівний розмір, від 13 до 81 слова: речення, довше за ліміт, я не ріжу, і воно стає окремим чанком.

*Чи є випадки розрізаних речень і як це впливає на ембеддинги?* У fixed — постійно, 176 з 212 чанків. Обрізаний шматок речення втрачає підмет або присудок, і вектор чанка частково описує думку, яку видно лише в сусідньому чанку. Для запиту про тепловий спектр гамма-сплеску fixed знайшов чанк, що починається з «a non-thermal (power law) and thermal blackbody components»: ключова фраза є, але звідки вона, з цього чанка не видно, і для RAG такий шматок поганий контекст. Overlap частково це компенсує, бо обрізане в одному чанку речення може цілком потрапити в сусідній.

*Як розмір overlap впливає на кількість чанків і покриття тексту?* Скрипт рахує це для fixed-чанків по 60 слів:

| overlap | чанків | слів у чанках | надлишок | речень, що цілком потрапили хоча б в один чанк |
|---|---|---|---|---|
| 0 | 181 | 9 359 | 1.00x | 59% |
| 10 | 191 | 10 969 | 1.17x | 70% |
| 15 | 212 | 12 089 | 1.29x | 75% |
| 20 | 242 | 13 599 | 1.45x | 79% |
| 30 | 303 | 17 549 | 1.88x | 87% |
| 40 | 426 | 25 199 | 2.69x | 92% |

Покриття слів за будь-якого overlap — 100%, текст не губиться. Змінюється інше: частка речень, які хоч в одному чанку стоять цілими. Без перекриття таких 59%, з overlap 15 — 75%, з overlap 40 — 92%. Але кожен відсоток покриття оплачується векторами: при overlap 40 (дві третини вікна) чанків у 2.4 раза більше, ніж без нього, і той самий текст лежить у середньому 2.7 раза. Я залишив overlap 15 слів (25% вікна), бо далі кількість чанків росте помітно швидше, ніж частка цілих речень.

## Частина 5. Гібридний пошук

`06_hybrid_search.py` будує BM25Okapi по title + abstract усіх 10 000 статей (нижній регістр, токени `[a-z0-9]+` з дефісами), бере топ-10 з BM25 і топ-10 з Pinecone і зливає їх через RRF: score(d) = Σ 1 / (k + rank(d)), k = 60, rank від 1.

| Запит | BM25, топ-1 | Векторний, топ-1 | RRF, топ-1 |
|---|---|---|---|
| BERT fine-tuning | QA-система для нормативів проєктування мостів на LLM (у тексті є BERT і fine-tuning) | Agentic Trading: LLM-агенти на фінансових ринках | те саме, що BM25 (нічия зі скором 0.01639 з векторним №1) |
| Yann LeCun convolutional networks | Computational optimization of CNNs using separated filters | Convolutional Neural Networks Applied to House Numbers Digit Classification (Sermanet, Chintala, LeCun, 2012) | Computational optimization of CNNs (BM25 №1 + vec №2) |
| making computers understand human emotions from text | DepressionEmo: датасет емоцій депресії | Arthur: розмовний агент з пам'яттю | DepressionEmo (BM25 №1 + vec №5) |

Кількість релевантних у топ-5 (оцінював вручну, за заголовком і анотацією):

| Запит | BM25 | Векторний | RRF |
|---|---|---|---|
| BERT fine-tuning | 5 з 5 (усі статті про BERT) | 0 з 5 (RL, LLM-агенти, test-time compute) | 3 з 5 |
| Yann LeCun convolutional networks | 5 з 5 про CNN, стаття LeCun на 4-му місці | 3 з 5, стаття LeCun на 1-му | 5 з 5 про CNN, стаття LeCun на 2-му |
| making computers understand human emotions from text | 3 з 5 (ще дві про текстові ігри LLM і молекули) | 3 з 5 (ще дві про емоції, але за обличчям) | 4 з 5 |

*Який метод дав кращий результат і чому?* Залежить від запиту, і саме тому гібрид має сенс. На «BERT fine-tuning» BM25 переміг беззаперечно: це точна абревіатура, і 43 документи у вибірці містять «BERT» дослівно. Векторний пошук тут провалився. Модель навчали на парах «заголовок + анотація», і короткий запит із двох слів вона закодувала у щось на кшталт «машинне навчання загалом», і зверху опинилися RL-статті. На перефразуванні про емоції обидва методи помиляються, але по-різному. Векторний зрозумів тему: знайшов «text-based emotion recognition» і «multimodal emotion recognition», хоча в запиті немає слова «recognition», проте не помітив уточнення «from text» і додав дві статті про розпізнавання емоцій за обличчям. BM25 зберіг «text», зате підтягнув «Can Large Language Models Play Text Games Well?» і MolCA лише через збіг слів «text» і «understand». RRF узяв у кожного найкраще й отримав 4 з 5. Запит з автором показує ще один бік. Автори в BM25-корпус не входять (індекс за умовою будується за заголовками й анотаціями), тому «Yann LeCun» для BM25 — просто невідомі слова, і він знаходить статті про CNN за словом «convolutional». Єдина стаття LeCun у вибірці опинилась у BM25 на 4-му місці, а у векторного пошуку на 1-му, бо це класична CNN-стаття про розпізнавання цифр, і модель знає, що такі статті цитують LeCun. У жодному запиті RRF не провалився так, як провалювався котрийсь з методів, а в запиті про емоції обійшов обидва.

*Чи є документи в топ-5 гібриду, яких немає в топ-5 окремих методів?* У моїх трьох запитах таких не виявилося, скрипт це рахує явно. Але механізм для них є, і він видний у даних. Стаття «Deep learning for affective computing: text-based emotion recognition» стоїть у BM25 на 7-му місці, а у векторного пошуку на 2-му. Сума 1/67 + 1/62 = 0.0311 майже вдвічі більша, ніж 1/61 = 0.0164 у документа, який перший лише в одному списку, тому в RRF вона піднялася на 2-ге місце. Документ, який в обох списках стоїть, скажімо, на 6-му місці, отримав би 2/66 = 0.0303 і потрапив би в топ-3 гібриду, не будучи в топ-5 жодного методу. На маленькій вибірці з 10 000 статей двом методам рідко вдається погодитися саме на середніх позиціях, тому таких випадків і не трапилося. І ще: коли списки не перетинаються (як для «BERT fine-tuning»), RRF просто чергує їх (BM25 №1, vec №1, BM25 №2, vec №2…) з однаковими скорами, і порядок усередині пари визначає лише те, який список злився першим.

*Як k впливає на видачу (k = 60 vs k = 1)?* k визначає, наскільки перше місце важливіше за десяте. При k = 1 внески 1/2, 1/3, 1/4…: перше місце в одному списку важить 0.5, і цього досить, щоб обігнати документ, який обидва методи поставили високо, але не першим. Так і сталося в запиті про емоції: при k = 1 «Arthur» (лише vec №1, скор 0.5) обійшов «Deep learning for affective computing» (BM25 №7 + vec №2 = 1/8 + 1/3 = 0.458). При k = 60 внески 1/61 і 1/70 відрізняються ледь-ледь, тож вирішує кількість списків, де документ присутній, а не точна позиція. У двох інших запитах порядок при k = 1 і k = 60 вийшов однаковий. Великий k робить RRF стійким до шуму у верхівці одного зі списків, тому 60 — стандартне значення з оригінальної статті про RRF.

## Частина 6. Аналіз і висновки

### 6.1. Семантичний пошук проти пошуку за ключовими словами

Семантичний пошук добре працює, коли запит описує ідею своїми словами: «teaching machines to recognize objects in pictures» знайшов статті про розпізнавання на зображеннях, «reinforcement learning agent learns a policy from rewards» — статті про MDP і value iteration, а на чанках «padding oracle attack on RSA» знайшов статтю про атаку Bleichenbacher, хоча її назви в запиті немає. Погано він працює на коротких запитах з точних термінів і імен: «BERT fine-tuning» він не зрозумів зовсім, а прізвище «LeCun» для нього не відрізняється від будь-якого іншого. BM25 навпаки: на абревіатурах, назвах методів, датасетів і генів він точний, бо шукає токен дослівно, але на перефразуванні збивається і реагує на загальні слова на кшталт «text» чи «understand». Загальне правило виходить таке: коли в запиті є точна назва (абревіатура, метод, датасет, прізвище), краще працює BM25, а коли запит переказує зміст своїми словами, краще працює векторний пошук. Наперед тип запиту зазвичай невідомий, тому за замовчуванням я б ставив гібрид.

### 6.2. Вплив розміру чанка

Чанк із 10–15 слів — це пів речення. Вектор такого шматка описує один-два терміни без контексту, і пошук починає знаходити чанки, де просто трапилося слово з запиту. До того ж specter2 навчали на парах «заголовок + анотація» по 200–500 токенів, і такий короткий вхід для неї нетиповий. Векторів стає в кілька разів більше, індекс росте, а для RAG кожен знайдений шматок марний без сусідів. Чанк на 500+ слів має протилежні проблеми. По-перше, він не влазить у 512 токенів, і модель мовчки відкидає хвіст: у наших даних це стосується 63 текстів, найдовший має 871 токен. По-друге, один вектор усереднює кілька тем, і конкретне питання, на яке відповідає один абзац із п'яти, губиться. Оптимум залежить від задачі й моделі. Для пошуку статей, як у нас, найкраща одиниця — ціла анотація: вона вкладається в контекст моделі в 99.4% випадків і має саме ту довжину, на якій модель навчали. Для RAG по довгих документах краще працюють чанки, рівні абзацу чи кільком реченням (у наших експериментах 45–60 слів), з перекриттям 15–25%, і речення при цьому краще не різати.

### 6.3. Невідповідна метрика

Якщо створити індекс з `metric="euclidean"`, а модель повертає одиничні вектори, нічого не зламається, зміниться тільки шкала скорів. Для ‖a‖ = ‖b‖ = 1:

‖a − b‖² = (a − b) · (a − b) = ‖a‖² − 2 a·b + ‖b‖² = 2 − 2 a·b = 2 − 2·cos(a, b).

Тобто квадрат L2 — це лінійна спадна функція від cosine. Що ближчий cosine до 1, то менша відстань, і порядок сусідів однаковий. Pinecone для euclidean повертає саме квадрат відстані, і «краще» тут означає «менше»: на наших даних це 0.28–0.32 для топ-5 замість cosine 0.84–0.86. Проблеми виникають деінде. Будь-який код, що відсікає результати за порогом на кшталт `score > 0.8`, перестане працювати, бо значення інвертовані. Але справжня проблема з'являється, коли вектори не нормалізовані: тоді L2 і cosine дають різний порядок, і, як показав експеримент у частині 3, у видачу пролазять документи з нормою, схожою на норму запиту, а не зі схожим змістом. Тому метрику треба обирати під модель: cosine або dotproduct для нормалізованих ембеддингів (dotproduct трохи дешевший, бо не ділить на норми), euclidean — коли модель навчали саме на L2 і вектори не нормалізують.

### 6.4. Обмеження Pinecone Starter

На безкоштовному тарифі (дані з документації Pinecone на листопад 2026) є один проєкт, до 5 serverless-індексів, усі тільки в AWS us-east-1, 2 ГБ сховища, 2 млн write units і 1 млн read units на місяць. Метадані одного вектора обмежені 40 КБ, тому повну анотацію я тримаю в parquet, а в Pinecone кладу лише перші 500 символів. У цьому завданні я використав 3 індекси з 5, і якби частина 4 вимагала ще двох експериментальних, довелося б видаляти старі. Для 10 мільйонів статей ці ліміти не підходять у принципі: самі вектори 768 × float32 — це 10⁷ × 3 КБ ≈ 30.7 ГБ, у 15 разів більше за безкоштовні 2 ГБ, і кожен upsert витрачає write units. Для такого обсягу потрібен платний тариф Standard або власний Qdrant, якщо дані не можна виносити в хмару. У самому індексі я б лишив тільки id, рік і категорію для фільтрів, а тексти й решту метаданих тримав окремо, наприклад у parquet на S3 або в Postgres. Індекс можна поділити на namespaces за галузями (cs, physics, math), тоді запит із фільтром за галуззю не зачіпає решту. Пам'ять зменшує квантизація або менший вимір вектора, хоча точність трохи падає. Окремо треба думати про час: на моєму GPU 10 000 ембеддингів рахуються приблизно за 70 секунд, тобто 10 мільйонів займуть близько 19 годин на одній карті, і приблизно стільки ж триватиме послідовний upsert батчами по 200 (50 батчів за 70 секунд). Кодування доведеться розносити на кілька GPU, а завантажувати паралельними запитами або через bulk import з об'єктного сховища, який Pinecone підтримує для serverless-індексів.

## Виводи скриптів

Повні виводи також лежать в `outputs/`. Проміжні рядки прогрес-барів прибрано, залишено фінальний.

<details>
<summary>Крок 1. 01_prepare_data.py</summary>

```text
$ python scripts/01_prepare_data.py
Читаємо датасет: 3269967it [00:56, 57800.38it/s]

Переглянуто валідних статей: 3269967
Випадкова вибірка (seed=42): 10000

Розподіл за категоріями (топ-10):
category
cs.CV                507
cs.LG                474
hep-ph               470
quant-ph             411
hep-th               395
cs.CL                301
astro-ph             295
cond-mat.mtrl-sci    259
gr-qc                210
cond-mat.mes-hall    201
Name: count, dtype: int64

Розподіл за роками:
year
2017     412
2018     439
2019     429
2020     542
2021     578
2022     556
2023     611
2024     760
2025     884
2026    1029
Name: count, dtype: int64

Приклад запису:
{'id': '0704.0071', 'title': 'Pairwise comparisons of typological profiles (of languages)', 'abstract': 'No abstract given; compares pairs of languages from World Atlas of Language Structures.', 'authors': 'Wichmann S., Holman E. W.', 'year': 2007, 'category': 'physics.soc-ph'}

Збережено в data/arxiv_subset.parquet
```

</details>

<details>
<summary>Крок 2. 02_embed.py</summary>

```text
$ python scripts/02_embed.py
Batches: 100%|██████████| 157/157 [01:09<00:00,  2.26it/s]
Оброблено текстів: 10000
Розмірність ембеддингів: 768
Норма першого ембеддингу: 1.000000
Збережено в embeddings/embeddings.npy, shape=(10000, 768)
```

</details>

<details>
<summary>Крок 3. 03_load_to_pinecone.py</summary>

```text
$ python scripts/03_load_to_pinecone.py
Створено індекс arxiv-papers (dim=768, metric=cosine)
Параметри індексу: dimension=768, metric=cosine, cloud=aws, region=us-east-1
Статей: 10000, ембеддинги: (10000, 768)

Завантаження в Pinecone: 100%|██████████| 50/50 [01:09<00:00,  1.39s/it]

Всього векторів в індексі: 10000
Приклад метаданих: {'arxiv_id': '0704.0071', 'title': 'Pairwise comparisons of typological profiles (of languages)', 'abstract': 'No abstract given; compares pairs of languages from World Atlas of Language Structures.', 'authors': 'Wichmann S., Holman E. W.', 'year': 2007, 'category': 'physics.soc-ph'}
```

</details>

<details>
<summary>Крок 4. 04_search.py</summary>

```text
$ python scripts/04_search.py
################################################################################
# 1. Семантичний пошук
################################################################################
Запит: 'teaching machines to recognize objects in pictures'

=== Топ-5 без фільтрів ===
1. [0.8601] Neural perceptual model to global-local vision for recognition of the logical structure of administrative documents
   cs.CV | 2013 | 1310.7440
   This paper gives the definition of Transparent Neural Network "TNN" for the simulation of the globallocal vision and its application to the segmentation of administrative document image. We have devel...
2. [0.8502] CITlab ARGUS for historical handwritten documents
   cs.CV | 2014 | 1412.3949
   We describe CITlab's recognition system for the HTRtS competition attached to the 14. International Conference on Frontiers in Handwriting Recognition, ICFHR 2014. The task comprises the recognition o...
3. [0.8471] Simulating reaction time for Eureka effect in visual object recognition using artificial neural network
   q-bio.NC | 2022 | 2207.00815
   The human brain can recognize objects hidden in even severely degraded images after observing them for a while, which is known as a type of Eureka effect, possibly associated with human creativity. A ...
4. [0.8460] Utilization of Deep Reinforcement Learning for saccadic-based object visual search
   cs.CV | 2016 | 1610.06492
   The paper focuses on the problem of learning saccades enabling visual object search. The developed system combines reinforcement learning with a neural network for learning to predict the possible out...
5. [0.8425] A Concept Learning Approach to Multisensory Object Perception
   cs.CV | 2014 | 1409.6745
   This paper presents a computational model of concept learning using Bayesian inference for a grammatically structured hypothesis space, and test the model on multisensory (visual and haptics) recognit...

################################################################################
# 2. Пошук з фільтрами за метаданими
################################################################################
Запит: 'reinforcement learning agent learns a policy from rewards'

=== Без фільтра ===
1. [0.9026] Multi-Agent Reinforcement Learning for Autonomous UAV Exploration in Wildfire Response
   cs.RO | 2026 | 2609.10433
   This study develops a deep reinforcement learning framework for training Unmanned Aerial Vehicle (UAV) agents to navigate and monitor simulated wildfire environments. Results show that agents learn in...
2. [0.8956] Human-Inspired Framework to Accelerate Reinforcement Learning
   cs.LG | 2023 | 2303.08115
   Reinforcement learning (RL) is crucial for data science decision-making but suffers from sample inefficiency, particularly in real-world scenarios with costly physical interactions. This paper introdu...
3. [0.8928] Utilization of Deep Reinforcement Learning for saccadic-based object visual search
   cs.CV | 2016 | 1610.06492
   The paper focuses on the problem of learning saccades enabling visual object search. The developed system combines reinforcement learning with a neural network for learning to predict the possible out...
4. [0.8872] Intervention Aided Reinforcement Learning for Safe and Practical Policy Optimization in Navigation
   cs.RO | 2018 | 1811.06187
   Combining deep neural networks with reinforcement learning has shown great potential in the next-generation intelligent control. However, there are challenges in terms of safety and cost in practical ...
5. [0.8862] Per-Domain Generalizing Policies: On Learning Efficient and Robust Q-Value Functions (Extended Version with Technical Appendix)
   cs.AI | 2026 | 2603.17544
   Learning per-domain generalizing policies is a key challenge in learning for planning. Standard approaches learn state-value functions represented as graph neural networks using supervised learning on...

=== A: cs.LG, 2022-2026  filter={'category': {'$eq': 'cs.LG'}, 'year': {'$gte': 2022}} ===
1. [0.8956] Human-Inspired Framework to Accelerate Reinforcement Learning
   cs.LG | 2023 | 2303.08115
   Reinforcement learning (RL) is crucial for data science decision-making but suffers from sample inefficiency, particularly in real-world scenarios with costly physical interactions. This paper introdu...
2. [0.8825] Deep Reinforcement Learning for Distributed and Uncoordinated Cognitive Radios Resource Allocation
   cs.LG | 2022 | 2205.13944
   This paper presents a novel deep reinforcement learning-based resource allocation technique for the multi-agent environment presented by a cognitive radio network where the interactions of the agents ...
3. [0.8767] Multi-Agent Learning of Numerical Methods for Hyperbolic PDEs with Factored Dec-MDP
   cs.LG | 2022 | 2205.15716
   Factored decentralized Markov decision process (Dec-MDP) is a framework for modeling sequential decision making problems in multi-agent systems. In this paper, we formalize the learning of numerical m...
4. [0.8737] Harnessing Discrete Representations For Continual Reinforcement Learning
   cs.LG | 2023 | 2312.01203
   Reinforcement learning (RL) agents make decisions using nothing but observations from the environment, and consequently, heavily rely on the representations of those observations. Though some recent b...
5. [0.8737] Operator Splitting Value Iteration
   cs.LG | 2022 | 2211.13937
   We introduce new planning and reinforcement learning algorithms for discounted MDPs that utilize an approximate model of the environment to accelerate the convergence of the value function. Inspired b...

=== B: до 2015 року, будь-яка категорія  filter={'year': {'$lt': 2015}} ===
1. [0.8724] Safe Exploration of State and Action Spaces in Reinforcement Learning
   cs.LG | 2014 | 1402.0560
   In this paper, we consider the important problem of safe exploration in reinforcement learning. While reinforcement learning is well-suited to domains with complex transition dynamics and high-dimensi...
2. [0.8535] Acceleration Operators in the Value Iteration Algorithms for Average Reward Markov Decision Processes
   math.OC | 2008 | 0806.0320
   One of the most widely used methods for solving average cost MDP problems is the value iteration method. This method, however, is often computationally impractical and restricted in size of solvable M...
3. [0.8492] KL-learning: Online solution of Kullback-Leibler control problems
   math.OC | 2011 | 1112.1996
   We introduce a stochastic approximation method for the solution of an ergodic Kullback-Leibler control problem. A Kullback-Leibler control problem is a Markov decision process on a finite state space ...
4. [0.8365] An Information-Theoretic Analysis of Thompson Sampling
   cs.LG | 2014 | 1403.5341
   We provide an information-theoretic analysis of Thompson sampling that applies across a broad range of online optimization problems in which a decision-maker must learn from partial feedback. This ana...
5. [0.8363] Cooperative equilibria in the finite iterated prisoner's dilemma
   nlin.AO | 2004 | nlin/0404023
   Nash equilibria are defined using uncorrelated behavioural or mixed joint probability distributions effectively assuming that players of bounded rationality must discard information to locate equilibr...

Порівняння видачі:
  Спільних між A і B: 0
  Спільних 'без фільтра' і A: 1, 'без фільтра' і B: 0
  без фільтра  score 0.8862-0.9026, роки 2016-2026, категорії: cs.AI, cs.CV, cs.LG, cs.RO
  A            score 0.8737-0.8956, роки 2022-2023, категорії: cs.LG
  B            score 0.8363-0.8724, роки 2004-2014, категорії: cs.LG, math.OC, nlin.AO
  Кандидатів після фільтра: A = 335, B = 3098 із 10000

################################################################################
# 3. Порівняння метрик схожості на локальних ембеддингах
################################################################################
Ембеддинги: (10000, 768), норми: min=1.000000, max=1.000000
Запит: 'teaching machines to recognize objects in pictures', норма запиту: 1.000000

--- cosine (більше = ближче) ---
1. [0.8601] Neural perceptual model to global-local vision for recognition of the logical structure of  (cs.CV, 2013)
2. [0.8502] CITlab ARGUS for historical handwritten documents  (cs.CV, 2014)
3. [0.8472] Simulating reaction time for Eureka effect in visual object recognition using artificial n  (q-bio.NC, 2022)
4. [0.8461] Utilization of Deep Reinforcement Learning for saccadic-based object visual search  (cs.CV, 2016)
5. [0.8425] A Concept Learning Approach to Multisensory Object Perception  (cs.CV, 2014)

--- dot product (більше = ближче) ---
1. [0.8601] Neural perceptual model to global-local vision for recognition of the logical structure of  (cs.CV, 2013)
2. [0.8502] CITlab ARGUS for historical handwritten documents  (cs.CV, 2014)
3. [0.8472] Simulating reaction time for Eureka effect in visual object recognition using artificial n  (q-bio.NC, 2022)
4. [0.8461] Utilization of Deep Reinforcement Learning for saccadic-based object visual search  (cs.CV, 2016)
5. [0.8425] A Concept Learning Approach to Multisensory Object Perception  (cs.CV, 2014)

--- L2 distance (менше = ближче) ---
1. [0.5289] Neural perceptual model to global-local vision for recognition of the logical structure of  (cs.CV, 2013)
2. [0.5474] CITlab ARGUS for historical handwritten documents  (cs.CV, 2014)
3. [0.5528] Simulating reaction time for Eureka effect in visual object recognition using artificial n  (q-bio.NC, 2022)
4. [0.5548] Utilization of Deep Reinforcement Learning for saccadic-based object visual search  (cs.CV, 2016)
5. [0.5613] A Concept Learning Approach to Multisensory Object Perception  (cs.CV, 2014)

Топ-5 cosine == dot: True
Топ-5 cosine == L2:  True
Макс. |cosine - dot| по всіх документах: 1.19e-07
Макс. |L2^2 - (2 - 2*cosine)| по всіх документах: 5.66e-07
Топ-5 Pinecone (metric=cosine) == локальний cosine: True

################################################################################
# 4. Ті самі метрики без нормалізації (500 випадкових статей)
################################################################################
Норми ненормалізованих векторів: min=13.71, max=19.10, mean=16.49; норма запиту 19.46

--- cosine (raw) ---
1. [норма 17.67] Low-cost Sensor Glove with Force Feedback for Learning from Demonstrations using Probabili  (cs.RO)
2. [норма 17.13] Petri Net Machines for Human-Agent Interaction  (cs.AI)
3. [норма 17.30] Adaptive Control: Algorithms, Analysis and Applications  (eess.SY)
4. [норма 17.42] Control of Cellular Automata by Moving Agents with Reinforcement Learning  (nlin.CG)
5. [норма 16.59] Generalizable Geometric Image Caption Synthesis  (cs.AI)

--- dot (raw) ---
1. [норма 17.67] Low-cost Sensor Glove with Force Feedback for Learning from Demonstrations using Probabili  (cs.RO)
2. [норма 18.72] Lie groups as 3-dimensional almost contact B-metric manifolds in two main classes  (math.DG)
3. [норма 18.00] Polynomial Equations: Theory and Practice  (math.AG)
4. [норма 18.41] Personalisation of d'Hondt's algorithm and its use in recommender ecosystems  (cs.HC)
5. [норма 17.75] A Knowledge-Driven LLM-Based Decision-Support System for Explainable Defect Analysis and M  (cs.AI)

--- L2 (raw) ---
1. [норма 17.67] Low-cost Sensor Glove with Force Feedback for Learning from Demonstrations using Probabili  (cs.RO)
2. [норма 17.13] Petri Net Machines for Human-Agent Interaction  (cs.AI)
3. [норма 17.30] Adaptive Control: Algorithms, Analysis and Applications  (eess.SY)
4. [норма 16.59] Generalizable Geometric Image Caption Synthesis  (cs.AI)
5. [норма 17.07] An Unsupervised Learning-based Framework for Effective Representation Extraction of Reacto  (eess.SP)

Спільних з cosine у топ-5: dot = 1, L2 = 4
```

</details>

<details>
<summary>Крок 5. 05_chunking.py</summary>

```text
$ python scripts/05_chunking.py
################################################################################
# 0. Довжина текстів у токенах (title [SEP] abstract)
################################################################################
max_seq_length моделі: 512
Токенів: median=211, p99=482, max=871
Текстів довших за 512 токенів: 63 із 10000

################################################################################
# 1. 30 статей із найдовшими анотаціями
################################################################################
Довжина анотацій: 301-365 слів, разом 9359 слів

################################################################################
# 2. Розбиття на чанки
################################################################################
Параметри: fixed size=60 слів, overlap=15; semantic max_words=60

fixed: 212 чанків, 7.1 на статтю, слів у чанку: min=26, mean=57.0, max=60
  обрізане речення в кінці чанка: 176 (83%)
  чанк починається посеред речення: 177 (83%)

semantic: 209 чанків, 7.0 на статтю, слів у чанку: min=13, mean=44.8, max=81
  обрізане речення в кінці чанка: 3 (1%)
  чанк починається посеред речення: 0 (0%)

Приклад (fixed), стаття «Stellar Motion Induced by Gravitational Instabilities in Protoplanetary Disks»:
  [0] We test the effect of assumptions about stellar motion on the behavior of gravitational in ... e center of the inertial reference frame. In the other, stellar motion
  [1] remain fixed at the center of the inertial reference frame. In the other, stellar motion i ... ons orbit a solar mass star, initially extend from 2.3 to 40 AU with a
  [2] simulations orbit a solar mass star, initially extend from 2.3 to 40 AU with a r^-1/2 surf ... verall behavior of the disk evolution is similar, except for weakening

Приклад (semantic), стаття «Stellar Motion Induced by Gravitational Instabilities in Protoplanetary Disks»:
  [0] We test the effect of assumptions about stellar motion on the behavior of gravitational in ... assumed to remain fixed at the center of the inertial reference frame.
  [1] In the other, stellar motion is handled properly by including an indirect potential in the ... reference frame as one which is accelerated by star/disk interactions.
  [2] The disks in both simulations orbit a solar mass star, initially extend from 2.3 to 40 AU  ... everywhere with a constant cooling time of two outer rotation periods.

################################################################################
# 3. Вплив overlap (fixed, size=60) на кількість чанків і покриття
################################################################################
 overlap  чанків  слів у чанках  надлишок   речень цілком в одному чанку
       0     181           9359     1.00x                           59%
      10     191          10969     1.17x                           70%
      15     212          12089     1.29x                           75%
      20     242          13599     1.45x                           79%
      30     303          17549     1.88x                           87%
      40     426          25199     2.69x                           92%

################################################################################
# 4. Ембеддинги і завантаження в Pinecone
################################################################################

Завантаження arxiv-chunks-fixed: 100%|██████████| 3/3 [00:02<00:00,  1.14it/s]
arxiv-chunks-fixed: 212 векторів

Завантаження arxiv-chunks-semantic: 100%|██████████| 3/3 [00:02<00:00,  1.10it/s]
arxiv-chunks-semantic: 209 векторів

################################################################################
# 5. Пошук по чанках
################################################################################

================================================================================
Запит: 'machine learning classification of landforms in Mars surface images'

--- fixed ---
1. [0.8447] Analysing high resolution digital Mars images using machine learning  (чанк 4/7)
   by their brightness, colour and strong connection to local topographic shading. In this study, a convolutional neural network (CNN) is applied to find further i...
2. [0.8351] Analysing high resolution digital Mars images using machine learning  (чанк 3/7)
   Previously a manual image analysis was conducted on 110 images from the southern hemisphere, captured by the High Resolution Imaging Science Experiment (HiRISE)...
3. [0.8168] Mars orientation and rotation angles  (чанк 4/7)
   (e.g. J2000). Such a precision is required to accurately determine the smaller and smaller geophysical signals observed in the high-accuracy data acquired from ...
4. [0.8111] Long-period oscillations of active region patterns: least-squares mapping on sec  (чанк 2/7)
   of their internal structure and sunspot distribution. We studied the oscillatory dynamics of two ARs: NOAA 11327 and NOAA 11726 using two different methods of p...
5. [0.8094] Analysing high resolution digital Mars images using machine learning  (чанк 7/7)
   end the model produced a 94% accuracy in recognising ice, 58% of these images showed small enough ice patches on them. The rest of the images was covered by too...
   унікальних статей у топ-5: 3

--- semantic ---
1. [0.8287] Analysing high resolution digital Mars images using machine learning  (чанк 3/7)
   Previously a manual image analysis was conducted on 110 images from the southern hemisphere, captured by the High Resolution Imaging Science Experiment (HiRISE)...
2. [0.8201] Analysing high resolution digital Mars images using machine learning  (чанк 1/7)
   The search for ephemeral liquid water on Mars is an ongoing activity. After the recession of the seasonal polar ice cap on Mars, small water ice patches may be ...
3. [0.8184] Long-period oscillations of active region patterns: least-squares mapping on sec  (чанк 2/7)
   We studied the oscillatory dynamics of two ARs: NOAA 11327 and NOAA 11726 using two different methods of pattern recognition. We developed a novel method of aut...
4. [0.8143] Analysing high resolution digital Mars images using machine learning  (чанк 4/7)
   In this study, a convolutional neural network (CNN) is applied to find further images with potential water ice patches in the latitude band between -40{\deg} an...
5. [0.8020] Analysing high resolution digital Mars images using machine learning  (чанк 6/7)
   This further training has been conducted now, incorporating the results of the previous test run. To retrain the model, 18646 chunks were analysed and 48 additi...
   унікальних статей у топ-5: 2

================================================================================
Запит: 'thermal component in the spectrum of a gamma-ray burst'

--- fixed ---
1. [0.8577] Connecting Prompt and Afterglow GRB emission I. Investigating the impact of opti  (чанк 1/7)
   Measuring GRB properties in their rest-frame is crucial to understand the physics at work in gamma-ray bursts. This can only be done for GRBs with known redshif...
2. [0.8504] The 999th Swift gamma-ray burst: Some like it thermal  (чанк 5/7)
   the trigger, lasting 70 seconds in the soft X-ray band, which was simultaneously detected from the optical band up to the MeV energy range. By combining Swift-B...
3. [0.8499] The 999th Swift gamma-ray burst: Some like it thermal  (чанк 6/7)
   a non-thermal (power law) and thermal blackbody components. The BB component contributes up to 35% of the luminosity in the 0.3-1000 keV band. The gamma-ray emi...
4. [0.8374] Connecting Prompt and Afterglow GRB emission I. Investigating the impact of opti  (чанк 2/7)
   may introduce biases in the distribution of rest-frame properties of the prompt emission, especially considering that we measure the redshift of only one third ...
5. [0.8268] The 999th Swift gamma-ray burst: Some like it thermal  (чанк 4/7)
   VLBA between day 4 and 140, suggest that the burst exploded in an environment characterised by a density profile scaling with the distance from the source (wind...
   унікальних статей у топ-5: 2

--- semantic ---
1. [0.8417] Connecting Prompt and Afterglow GRB emission I. Investigating the impact of opti  (чанк 2/7)
   Since redshifts are usually measured from the optical spectrum of the afterglow, correlations between prompt and afterglow emissions may introduce biases in the...
2. [0.8413] The 999th Swift gamma-ray burst: Some like it thermal  (чанк 6/8)
   By combining Swift-BAT/XRT and Fermi-GBM data, the broadband (0.3-1000 keV) time resolved spectral analysis of the flare reveals the coexistence of a non-therma...
3. [0.8384] Connecting Prompt and Afterglow GRB emission I. Investigating the impact of opti  (чанк 1/7)
   Measuring GRB properties in their rest-frame is crucial to understand the physics at work in gamma-ray bursts. This can only be done for GRBs with known redshif...
4. [0.8316] The 999th Swift gamma-ray burst: Some like it thermal  (чанк 7/8)
   The gamma-ray emission observed in Swift-BAT and Fermi-GBM anticipates and lasts less than the soft X-ray emission as observed by Swift-XRT, arguing against a C...
5. [0.8303] The 999th Swift gamma-ray burst: Some like it thermal  (чанк 2/8)
   The multiwavelength light curve from 500 s to 140 days can be modelled through a standard forward shock afterglow but requires an additional component to reprod...
   унікальних статей у топ-5: 2

================================================================================
Запит: 'recognizing facial expressions and emotions in videos recorded in the wild'

--- fixed ---
1. [0.8498] AffWild Net and Aff-Wild Database  (чанк 3/7)
   wild" emotions recognition. "In the wild" means that the images analyzed for the recognition task, come from from real life sources(online videos, online photos...
2. [0.8152] AffWild Net and Aff-Wild Database  (чанк 4/7)
   of this project is to study the previous work that was done for the "in the wild" emotions recognition concept, design a new dataset which has as a standard the...
3. [0.8118] AffWild Net and Aff-Wild Database  (чанк 2/7)
   an emotion is and arousal shows how much it is activated. Recent deep learning models, that have to do with emotions recognition, are using the second approach,...
4. [0.8070] AffWild Net and Aff-Wild Database  (чанк 1/7)
   Emotions recognition is the task of recognizing people's emotions. Usually it is achieved by analyzing expression of peoples faces. There are two ways for repre...
5. [0.7941] AffWild Net and Aff-Wild Database  (чанк 7/7)
   images that look as good as the real ones, while it can also predict valence and arousal values for both real and fake images. Finally, the database created ear...
   унікальних статей у топ-5: 1

--- semantic ---
1. [0.8421] AffWild Net and Aff-Wild Database  (чанк 3/7)
   Moreover, a more interesting concept, which is useful in real life is the "in the wild" emotions recognition. "In the wild" means that the images analyzed for t...
2. [0.8253] AffWild Net and Aff-Wild Database  (чанк 4/7)
   The purpose of this project is to study the previous work that was done for the "in the wild" emotions recognition concept, design a new dataset which has as a ...
3. [0.8056] AffWild Net and Aff-Wild Database  (чанк 1/7)
   Emotions recognition is the task of recognizing people's emotions. Usually it is achieved by analyzing expression of peoples faces. There are two ways for repre...
4. [0.7979] AffWild Net and Aff-Wild Database  (чанк 2/7)
   Recent deep learning models, that have to do with emotions recognition, are using the second approach, valence and arousal....
5. [0.7896] AffWild Net and Aff-Wild Database  (чанк 5/7)
   Then, inspired by them a new database is created which includes 507.208 frames in total from 106 videos, which were gathered from online sources. Then, the data...
   унікальних статей у топ-5: 1

================================================================================
Запит: 'padding oracle attack on RSA encryption'

--- fixed ---
1. [0.8844] A Bleichenbacher bit-by-bit oracle attack from partial message knowledge  (чанк 1/7)
   Oracle attacks show the importance of a correct implementation of cryptographic standards when translated into code. A notable example is the Bleichenbacher att...
2. [0.8467] A Bleichenbacher bit-by-bit oracle attack from partial message knowledge  (чанк 7/7)
   can also be used to extract the few least significant bytes of the message with an increased cost where the main complexity is finding a second valid message wi...
3. [0.8410] A Bleichenbacher bit-by-bit oracle attack from partial message knowledge  (чанк 2/7)
   attacker knowing a few least significant bytes of an RSA message can take advantage of a server with an oracle side-channel to decrypt the full message bit by b...
4. [0.8303] A Bleichenbacher bit-by-bit oracle attack from partial message knowledge  (чанк 6/7)
   part. The resulting string either gives a valid padding or not depending on the value of the unknown bit. The attacker can minimize the number of oracle calls a...
5. [0.8200] A Bleichenbacher bit-by-bit oracle attack from partial message knowledge  (чанк 3/7)
   decrypted message starts with the 00 02 bytes and a second one revealing if the decrypted message is fully PKCS compliant. For an attacker knowing the three lea...
   унікальних статей у топ-5: 1

--- semantic ---
1. [0.8798] A Bleichenbacher bit-by-bit oracle attack from partial message knowledge  (чанк 1/7)
   Oracle attacks show the importance of a correct implementation of cryptographic standards when translated into code. A notable example is the Bleichenbacher att...
2. [0.8624] A Bleichenbacher bit-by-bit oracle attack from partial message knowledge  (чанк 2/7)
   This paper shows how an attacker knowing a few least significant bytes of an RSA message can take advantage of a server with an oracle side-channel to decrypt t...
3. [0.8353] A Bleichenbacher bit-by-bit oracle attack from partial message knowledge  (чанк 6/7)
   The resulting string either gives a valid padding or not depending on the value of the unknown bit. The attacker can minimize the number of oracle calls at the ...
4. [0.8298] A Bleichenbacher bit-by-bit oracle attack from partial message knowledge  (чанк 7/7)
   Finally, the same method is adapted to show how it can also be used to extract the few least significant bytes of the message with an increased cost where the m...
5. [0.8211] A Bleichenbacher bit-by-bit oracle attack from partial message knowledge  (чанк 3/7)
   We will consider two oracles that can be tested with chosen ciphertexts: one revealing whether the decrypted message starts with the 00 02 bytes and a second on...
   унікальних статей у топ-5: 1
```

</details>

<details>
<summary>Крок 6. 06_hybrid_search.py</summary>

```text
$ python scripts/06_hybrid_search.py
BM25-індекс побудовано: 10000 документів

==========================================================================================
Запит: 'BERT fine-tuning'
==========================================================================================

--- BM25 (топ-5) ---
1. [ 18.85] Question answering system of bridge design specification based on large language mode  (cs.CL, 2024)
2. [ 16.58] Fine-Tuning Transformers for Identifying Self-Reporting Potential Cases and Symptoms   (cs.CL, 2021)
3. [ 15.37] BinaryBERT: Pushing the Limit of BERT Quantization  (cs.CL, 2020)
4. [ 12.42] A Simple but Effective Method to Incorporate Multi-turn Context with BERT for Convers  (cs.CL, 2019)
5. [ 11.70] HUBERT Untangles BERT to Improve Transfer across NLP Tasks  (cs.CL, 2019)

--- Векторний, Pinecone (топ-5) ---
1. [0.8712] Agentic Trading: When LLM Agents Meet Financial Markets  (cs.AI, 2026)
2. [0.8641] Utilization of Deep Reinforcement Learning for saccadic-based object visual search  (cs.CV, 2016)
3. [0.8630] A study of first-passage time minimization via Q-learning in heated gridworlds  (math.OC, 2021)
4. [0.8581] Human-Inspired Framework to Accelerate Reinforcement Learning  (cs.LG, 2023)
5. [0.8544] A Survey of Test-Time Compute: From Intuitive Inference to Deliberate Reasoning  (cs.AI, 2025)

--- Гібридний RRF, k=60 (топ-5) ---
1. [RRF 0.01639] Question answering system of bridge design specification based on large language mode  (cs.CL, 2024)  [BM25 #1, vec #-]
2. [RRF 0.01639] Agentic Trading: When LLM Agents Meet Financial Markets  (cs.AI, 2026)  [BM25 #-, vec #1]
3. [RRF 0.01613] Fine-Tuning Transformers for Identifying Self-Reporting Potential Cases and Symptoms   (cs.CL, 2021)  [BM25 #2, vec #-]
4. [RRF 0.01613] Utilization of Deep Reinforcement Learning for saccadic-based object visual search  (cs.CV, 2016)  [BM25 #-, vec #2]
5. [RRF 0.01587] BinaryBERT: Pushing the Limit of BERT Quantization  (cs.CL, 2020)  [BM25 #3, vec #-]

Документів у топ-5 RRF, яких немає в топ-5 жодного методу: 0

--- RRF k=1 vs k=60 (топ-5) ---
1. k=60: [0.0164] Question answering system of bridge design sp | k=1: [0.5000] Question answering system of bridge design sp
2. k=60: [0.0164] Agentic Trading: When LLM Agents Meet Financi | k=1: [0.5000] Agentic Trading: When LLM Agents Meet Financi
3. k=60: [0.0161] Fine-Tuning Transformers for Identifying Self | k=1: [0.3333] Fine-Tuning Transformers for Identifying Self
4. k=60: [0.0161] Utilization of Deep Reinforcement Learning fo | k=1: [0.3333] Utilization of Deep Reinforcement Learning fo
5. k=60: [0.0159] BinaryBERT: Pushing the Limit of BERT Quantiz | k=1: [0.2500] BinaryBERT: Pushing the Limit of BERT Quantiz
Порядок однаковий: True

==========================================================================================
Запит: 'Yann LeCun convolutional networks'
==========================================================================================

--- BM25 (топ-5) ---
1. [ 12.84] Computational optimization of convolutional neural networks using separated filters a  (cs.CV, 2020)
2. [ 12.65] Spatial Bias for Attention-free Non-local Neural Networks  (cs.CV, 2023)
3. [ 12.12] Dual Convexified Convolutional Neural Networks  (cs.LG, 2022)
4. [ 11.77] Convolutional Neural Networks Applied to House Numbers Digit Classification  (cs.CV, 2012)
5. [ 11.12] Comb Convolution for Efficient Convolutional Architecture  (cs.CV, 2019)

--- Векторний, Pinecone (топ-5) ---
1. [0.8933] Convolutional Neural Networks Applied to House Numbers Digit Classification  (cs.CV, 2012)
2. [0.8765] Computational optimization of convolutional neural networks using separated filters a  (cs.CV, 2020)
3. [0.8725] ConFuse: Convolutional Transform Learning Fusion Framework For Multi-Channel Data Ana  (cs.LG, 2020)
4. [0.8716] CITlab ARGUS for historical handwritten documents  (cs.CV, 2014)
5. [0.8693] Proceedings of ICML 2021 Workshop on Theoretic Foundation, Criticism, and Application  (cs.LG, 2021)

--- Гібридний RRF, k=60 (топ-5) ---
1. [RRF 0.03252] Computational optimization of convolutional neural networks using separated filters a  (cs.CV, 2020)  [BM25 #1, vec #2]
2. [RRF 0.03202] Convolutional Neural Networks Applied to House Numbers Digit Classification  (cs.CV, 2012)  [BM25 #4, vec #1]
3. [RRF 0.03102] ConFuse: Convolutional Transform Learning Fusion Framework For Multi-Channel Data Ana  (cs.LG, 2020)  [BM25 #6, vec #3]
4. [RRF 0.01613] Spatial Bias for Attention-free Non-local Neural Networks  (cs.CV, 2023)  [BM25 #2, vec #-]
5. [RRF 0.01587] Dual Convexified Convolutional Neural Networks  (cs.LG, 2022)  [BM25 #3, vec #-]

Документів у топ-5 RRF, яких немає в топ-5 жодного методу: 0

--- RRF k=1 vs k=60 (топ-5) ---
1. k=60: [0.0325] Computational optimization of convolutional n | k=1: [0.8333] Computational optimization of convolutional n
2. k=60: [0.0320] Convolutional Neural Networks Applied to Hous | k=1: [0.7000] Convolutional Neural Networks Applied to Hous
3. k=60: [0.0310] ConFuse: Convolutional Transform Learning Fus | k=1: [0.3929] ConFuse: Convolutional Transform Learning Fus
4. k=60: [0.0161] Spatial Bias for Attention-free Non-local Neu | k=1: [0.3333] Spatial Bias for Attention-free Non-local Neu
5. k=60: [0.0159] Dual Convexified Convolutional Neural Network | k=1: [0.2500] Dual Convexified Convolutional Neural Network
Порядок однаковий: True

==========================================================================================
Запит: 'making computers understand human emotions from text'
==========================================================================================

--- BM25 (топ-5) ---
1. [ 20.41] DepressionEmo: A novel dataset for multilabel classification of depression emotions  (cs.CL, 2024)
2. [ 14.71] Emoji-based Fine-grained Attention Network for Sentiment Analysis in the Microblog Co  (cs.CL, 2022)
3. [ 13.83] Embedded Emotions -- A Data Driven Approach to Learn Transferable Feature Representat  (eess.AS, 2020)
4. [ 13.22] Can Large Language Models Play Text Games Well? Current State-of-the-Art and Open Que  (cs.CL, 2023)
5. [ 12.96] MolCA: Molecular Graph-Language Modeling with Cross-Modal Projector and Uni-Modal Ada  (cs.CL, 2023)

--- Векторний, Pinecone (топ-5) ---
1. [0.8734] Arthur: a new ECA that uses Memory to improve Communication  (cs.HC, 2021)
2. [0.8634] Deep learning for affective computing: text-based emotion recognition in decision sup  (cs.CL, 2018)
3. [0.8623] UniMEEC: Towards Unified Multimodal Emotion Recognition and Emotion Cause  (cs.CL, 2024)
4. [0.8623] Continuous Emotion Recognition via Deep Convolutional Autoencoder and Support Vector   (cs.CV, 2020)
5. [0.8591] DepressionEmo: A novel dataset for multilabel classification of depression emotions  (cs.CL, 2024)

--- Гібридний RRF, k=60 (топ-5) ---
1. [RRF 0.03178] DepressionEmo: A novel dataset for multilabel classification of depression emotions  (cs.CL, 2024)  [BM25 #1, vec #5]
2. [RRF 0.03105] Deep learning for affective computing: text-based emotion recognition in decision sup  (cs.CL, 2018)  [BM25 #7, vec #2]
3. [RRF 0.01639] Arthur: a new ECA that uses Memory to improve Communication  (cs.HC, 2021)  [BM25 #-, vec #1]
4. [RRF 0.01613] Emoji-based Fine-grained Attention Network for Sentiment Analysis in the Microblog Co  (cs.CL, 2022)  [BM25 #2, vec #-]
5. [RRF 0.01587] Embedded Emotions -- A Data Driven Approach to Learn Transferable Feature Representat  (eess.AS, 2020)  [BM25 #3, vec #-]

Документів у топ-5 RRF, яких немає в топ-5 жодного методу: 0

--- RRF k=1 vs k=60 (топ-5) ---
1. k=60: [0.0318] DepressionEmo: A novel dataset for multilabel | k=1: [0.6667] DepressionEmo: A novel dataset for multilabel
2. k=60: [0.0311] Deep learning for affective computing: text-b | k=1: [0.5000] Arthur: a new ECA that uses Memory to improve
3. k=60: [0.0164] Arthur: a new ECA that uses Memory to improve | k=1: [0.4583] Deep learning for affective computing: text-b
4. k=60: [0.0161] Emoji-based Fine-grained Attention Network fo | k=1: [0.3333] Emoji-based Fine-grained Attention Network fo
5. k=60: [0.0159] Embedded Emotions -- A Data Driven Approach t | k=1: [0.2500] Embedded Emotions -- A Data Driven Approach t
Порядок однаковий: False

==========================================================================================
Зведення: топ-1 кожного методу
==========================================================================================

'BERT fine-tuning'
  BM25:   Question answering system of bridge design specification based on large language mode  (cs.CL, 2024)
  Vector: Agentic Trading: When LLM Agents Meet Financial Markets  (cs.AI, 2026)
  RRF:    Question answering system of bridge design specification based on large language mode  (cs.CL, 2024)

'Yann LeCun convolutional networks'
  BM25:   Computational optimization of convolutional neural networks using separated filters a  (cs.CV, 2020)
  Vector: Convolutional Neural Networks Applied to House Numbers Digit Classification  (cs.CV, 2012)
  RRF:    Computational optimization of convolutional neural networks using separated filters a  (cs.CV, 2020)

'making computers understand human emotions from text'
  BM25:   DepressionEmo: A novel dataset for multilabel classification of depression emotions  (cs.CL, 2024)
  Vector: Arthur: a new ECA that uses Memory to improve Communication  (cs.HC, 2021)
  RRF:    DepressionEmo: A novel dataset for multilabel classification of depression emotions  (cs.CL, 2024)
```

</details>
