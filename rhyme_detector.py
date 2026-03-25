import os
import re
import string
from pathlib import Path
from collections import Counter

import pymorphy3 as pymorphy2
import pandas as pd
from tqdm import tqdm
from ruaccent import RUAccent

# ─────────────────────────────────────────────
# Инициализация
# ─────────────────────────────────────────────

morph = pymorphy2.MorphAnalyzer()

accentizer = RUAccent()
accentizer.load(omograph_model_size='turbo', use_dictionary=True)

VOWELS = set('аеёиоуыэюяАЕЁИОУЫЭЮЯ')

# Схемы стоп: 1 — сильная позиция, 0 — слабая
FEET = {
    'ямб':        [0, 1],
    'хорей':      [1, 0],
    'дактиль':    [1, 0, 0],
    'амфибрахий': [0, 1, 0],
    'анапест':    [0, 0, 1],
}

MIN_FEET = 2
MAX_FEET = 8

# Пороги уверенности
CONFIDENT_THRESHOLD = 0.78
POSSIBLE_THRESHOLD  = 0.58


# ─────────────────────────────────────────────
# 1. Текстовая предобработка
# ─────────────────────────────────────────────

def clean_line(line: str) -> str:
    """Убирает пунктуацию, лишние пробелы, приводит к нижнему регистру."""
    line = line.strip()
    # Оставляем буквы, дефис (для сложных слов) и пробелы
    line = re.sub(r'[^\w\s\-]', '', line, flags=re.UNICODE)
    line = re.sub(r'\s+', ' ', line)
    return line.strip()


def split_syllables_word(word: str) -> list[str]:
    """
    Грубое слогоделение: каждый слог — это всё до следующей гласной включительно.
    Нам важно не красивое слогоделение, а правильный СЧЁТ слогов и позиция ударного.
    Возвращает список 'слогов' как строк.
    """
    syllables = []
    current = ''
    for ch in word:
        current += ch
        if ch in VOWELS:
            syllables.append(current)
            current = ''
    if current:  # финальные согласные прилепляем к последнему слогу
        if syllables:
            syllables[-1] += current
        else:
            syllables.append(current)  # слово без гласных (ъ, й и т.п.)
    return syllables


def count_syllables(word: str) -> int:
    return sum(1 for ch in word if ch in VOWELS)


# ─────────────────────────────────────────────
# 2. Расстановка ударений
# ─────────────────────────────────────────────

STRESS_MARK = '+'  # ruaccent ставит + перед ударной гласной

def get_stressed_syllable_index(word_accented: str) -> int | None:
    """
    Принимает слово с + перед ударной гласной (формат ruaccent).
    Например: 'мо+я', 'Сильн+а', 'безд+ейственным'
    Возвращает индекс ударного слога (0-based) или None.
    """
    syllable_idx = -1
    i = 0
    # Убираем + из слова чтобы считать слоги чисто
    word_clean = word_accented.replace(STRESS_MARK, '')
    
    i_clean = 0  # позиция в чистом слове
    i_acc   = 0  # позиция в слове с маркером
    
    while i_acc < len(word_accented):
        ch = word_accented[i_acc]
        
        if ch == STRESS_MARK:
            # Следующий символ — ударная гласная
            i_acc += 1
            if i_acc < len(word_accented) and word_accented[i_acc] in VOWELS:
                syllable_idx += 1
                return syllable_idx
            # Если после + не гласная — игнорируем маркер
            continue
        
        if ch in VOWELS:
            syllable_idx += 1
        
        i_acc += 1
    
    return None



def has_yo(word: str) -> bool:
    return 'ё' in word.lower()


def yo_syllable_index(word: str) -> int | None:
    """Ударение на слоге с ё — стопроцентная гарантия."""
    idx = -1
    for ch in word.lower():
        if ch in VOWELS:
            idx += 1
            if ch == 'ё':
                return idx
    return None


# Служебные части речи — как правило безударные (клитики)
CLITIC_POS = {'PREP', 'CONJ', 'PRCL', 'INTJ'}

# Односложные слова, которые МОГУТ нести ударение (не клитики)
STRESSED_MONOSYLLABLES = {
    'вот', 'вон', 'уж', 'раз', 'нет', 'да', 'так', 'как', 'кто',
    'что', 'всё', 'сам', 'ведь', 'лишь', 'ни', 'же', 'бы',
}

def accent_word(word: str, accented_text_word: str) -> list[int] | None:
    """
    Возвращает бинарный список по слогам: 1 — ударный, 0 — безударный.
    None если слово без гласных (предлоги типа 'в', 'с').
    
    Приоритеты:
    1. Буква ё — всегда ударная, без вопросов
    2. Односложные слова — логика через POS
    3. Ударение от ruaccent
    """
    word_lower = word.lower()
    n_syl = count_syllables(word_lower)
    
    if n_syl == 0:
        return None  # 'в', 'с', 'к' — вообще нет гласных
    
    result = [0] * n_syl
    
    # Приоритет 1: буква ё
    if has_yo(word_lower):
        idx = yo_syllable_index(word_lower)
        if idx is not None:
            result[idx] = 1
            return result
    
    # Приоритет 2: односложные слова
    if n_syl == 1:
        parsed = morph.parse(word_lower)[0]
        pos = parsed.tag.POS
        if pos in CLITIC_POS and word_lower not in STRESSED_MONOSYLLABLES:
            result[0] = 0  # безударная клитика
        else:
            result[0] = 1  # несёт ударение
        return result
    
    # Приоритет 3: ruaccent
    stressed_idx = get_stressed_syllable_index(accented_text_word)
    if stressed_idx is not None and stressed_idx < n_syl:
        result[stressed_idx] = 1
        return result
    
    # Если ruaccent не дал результата — возвращаем None (неизвестно)
    return None


def accent_line(line: str) -> tuple[list[int], float]:
    """
    Принимает строку текста.
    Возвращает:
        pattern  — список 0/1 по слогам всей строки
        coverage — доля слогов, для которых ударение определено уверенно
    
    ruaccent работает на уровне ТЕКСТА (важно для омографов),
    поэтому передаём строку целиком.
    """
    if not line.strip():
        return [], 1.0
    
    # ruaccent расставляет ударения сразу для всей строки — это ключевое,
    # именно так он разрешает омографы через контекст
    try:
        accented_line = accentizer.process_all(line)
    except Exception:
        accented_line = line  # fallback: без ударений
    
    words_original = line.split()
    words_accented  = accented_line.split()
    
    # Если количество слов разошлось после обработки — берём оригинал
    if len(words_original) != len(words_accented):
        words_accented = words_original
    
    pattern  = []
    known    = 0
    total    = 0
    
    for w_orig, w_acc in zip(words_original, words_accented):
        accent = accent_word(w_orig, w_acc)
        n_syl  = count_syllables(w_orig.lower())
        
        if accent is None:
            # Слово без гласных — пропускаем
            continue
        
        if n_syl == 0:
            continue
        
        pattern.extend(accent)
        total += n_syl
        
        # Считаем покрытие: слог считается «известным»,
        # если в слове есть ё, оно односложное (логика выше), или ruaccent дал ответ
        if 1 in accent:
            known += n_syl
        # Иначе ударение неизвестно — все слоги слова идут в «неизвестные»
    
    coverage = known / total if total > 0 else 0.0
    return pattern, coverage


# ─────────────────────────────────────────────
# 3. Анализ метра
# ─────────────────────────────────────────────

def build_template(foot: list[int], n_feet: int, anacrusis: int = 0) -> list[int]:
    """
    Строит эталонную схему ударений для размера.
    anacrusis — количество слогов затакта (для проверки нескольких вариантов).
    """
    base = foot * n_feet
    return ([0] * anacrusis + base)


def score_pattern_vs_template(pattern: list[int], template: list[int]) -> float:
    """
    Сравнивает реальную схему с эталоном.
    
    Ключевое изменение: штрафуем за НЕПОКРЫТЫЕ слоги.
    Шаблон должен покрывать строку примерно полностью — 
    допускаем расхождение в 1-2 слога (каталектика).
    
    Штрафы:
    - Ударный на слабой позиции    → 0.0
    - Безударный на сильной позиции → 0.5  (пиррихий)
    - Совпадение                    → 1.0
    - Непокрытые шаблоном слоги     → 0.0 за каждый
    """
    if not template or not pattern:
        return 0.0
    
    len_p = len(pattern)
    len_t = len(template)
    
    # Допустимое расхождение длин: не более 2 слогов (каталектика/гиперкаталектика)
    if abs(len_p - len_t) > 2:
        # Сильный штраф за несоответствие длины, но не 0 — вдруг всё же похоже
        length_penalty = 1.0 - (abs(len_p - len_t) - 2) * 0.15
        length_penalty = max(length_penalty, 0.1)
    else:
        length_penalty = 1.0
    
    # Сравниваем по перекрытию
    overlap = min(len_p, len_t)
    score = 0.0
    for i in range(overlap):
        p = pattern[i]
        t = template[i]
        if p == t:
            score += 1.0
        elif p == 0 and t == 1:
            score += 0.5   # пиррихий
        else:
            score += 0.0   # сверхсхемное ударение
    
    # Нормируем по МАКСИМАЛЬНОЙ длине — непокрытые слоги дают 0
    score = score / max(len_p, len_t)
    
    return score * length_penalty



# В analyse_meter убираем цикл по анакрузам:

def analyse_meter(patterns: list[list[int]]) -> list[dict]:
    patterns = [p for p in patterns if p]
    if not patterns:
        return []
    
    candidates = []
    
    for meter_name, foot in FEET.items():
        for n_feet in range(MIN_FEET, MAX_FEET + 1):
            template = build_template(foot, n_feet, anacrusis=0)
            
            line_scores = []
            for pattern in patterns:
                s = score_pattern_vs_template(pattern, template)
                line_scores.append(s)
            
            avg_score = sum(line_scores) / len(line_scores)
            min_score = min(line_scores)
            
            candidates.append({
                'meter':     meter_name,
                'feet':      n_feet,
                'score':     avg_score,
                'min_score': min_score,
                'template':  template,
            })
    
    candidates.sort(key=lambda x: x['score'], reverse=True)
    return candidates

def analyse_meter_split(patterns: list[list[int]]) -> dict | None:
    """
    Пробуем разбить строки на чётные/нечётные и найти разностопный размер.
    Возвращает результат если он лучше чем единый размер, иначе None.
    """
    patterns = [p for p in patterns if p]
    
    # Нужно минимум 4 строки чтобы было что анализировать
    if len(patterns) < 4:
        return None
    
    odd_patterns  = patterns[0::2]  # нечётные: 0, 2, 4...
    even_patterns = patterns[1::2]  # чётные:   1, 3, 5...
    
    odd_candidates  = analyse_meter(odd_patterns)
    even_candidates = analyse_meter(even_patterns)
    
    if not odd_candidates or not even_candidates:
        return None
    
    best_odd  = odd_candidates[0]
    best_even = even_candidates[0]
    
    # Интересно только если размер одинаковый но стопность разная
    if best_odd['meter'] != best_even['meter']:
        return None
    if best_odd['feet'] == best_even['feet']:
        return None
    
    # Score разностопного решения — среднее двух
    combined_score = (best_odd['score'] + best_even['score']) / 2
    
    return {
        'meter':     best_odd['meter'],
        'feet_odd':  best_odd['feet'],
        'feet_even': best_even['feet'],
        'score':     combined_score,
        'score_odd':  best_odd['score'],
        'score_even': best_even['score'],
    }

def get_line_lengths(patterns: list[list[int]]) -> list[int]:
    """Длины паттернов строк в слогах."""
    return [len(p) for p in patterns if p]


def cluster_by_length(patterns: list[list[int]], tolerance: int = 2) -> dict[str, list[list[int]]]:
    """
    Группируем строки по длине с допуском ±tolerance слогов.
    Возвращает словарь {метка_группы: [паттерны]}.
    
    Например строки длиной 11,12,11,12,11,12 → две группы: '11': [...], '12': [...]
    Строки длиной 11,11,11,8 → две группы: '11': [...], '8': [...]
    """
    if not patterns:
        return {}
    
    lengths = [len(p) for p in patterns]
    
    # Жадная кластеризация: идём по уникальным длинам,
    # сливаем в один кластер если разница <= tolerance
    sorted_lengths = sorted(set(lengths))
    clusters_lengths = []  # список групп длин
    
    current_cluster = [sorted_lengths[0]]
    for l in sorted_lengths[1:]:
        if l - current_cluster[-1] <= tolerance:
            current_cluster.append(l)
        else:
            clusters_lengths.append(current_cluster)
            current_cluster = [l]
    clusters_lengths.append(current_cluster)
    
    # Присваиваем каждой строке метку кластера (медианная длина)
    def get_cluster_label(length):
        for cluster in clusters_lengths:
            if length in cluster:
                return str(round(sum(cluster) / len(cluster)))
        return str(length)
    
    result = {}
    for pattern in patterns:
        label = get_cluster_label(len(pattern))
        result.setdefault(label, []).append(pattern)
    
    return result


def find_repetition_scheme(patterns: list[list[int]], tolerance: int = 2) -> list[int] | None:
    """
    Ищет периодическую схему чередования длин строк.
    Возвращает список меток групп в порядке чередования, или None если схемы нет.
    
    Например:
    [12, 12, 12, 8] → период [12, 12, 12, 8] (четверостишие)
    [12, 8, 12, 8]  → период [12, 8]
    [12, 12, 8, 12, 12, 8] → период [12, 12, 8]
    """
    if not patterns:
        return None
    
    lengths = [len(p) for p in patterns]
    n = len(lengths)
    
    # Квантизируем длины по кластерам с допуском
    sorted_lengths = sorted(set(lengths))
    clusters = []
    current = [sorted_lengths[0]]
    for l in sorted_lengths[1:]:
        if l - current[-1] <= tolerance:
            current.append(l)
        else:
            clusters.append(current)
            current = [l]
    clusters.append(current)
    
    def quantize(l):
        for i, cluster in enumerate(clusters):
            if l in cluster:
                return i
        return -1
    
    quantized = [quantize(l) for l in lengths]
    
    # Если все строки одной длины — нет разностопности
    if len(set(quantized)) == 1:
        return None
    
    # Ищем минимальный период который объясняет всю последовательность
    # Проверяем периоды от 2 до min(8, n//2)
    max_period = min(8, n // 2)
    
    for period in range(2, max_period + 1):
        candidate = quantized[:period]
        # Проверяем что вся последовательность — повторение этого периода
        # с допуском: последний неполный период тоже ок
        matches = 0
        total = 0
        for i, q in enumerate(quantized):
            expected = candidate[i % period]
            total += 1
            if q == expected:
                matches += 1
        
        if total > 0 and matches / total >= 0.85:  # 85% строк вписываются
            return candidate
    
    return None


def analyse_meter_complex(patterns: list[list[int]]) -> dict | None:
    """
    Ищет разностопный размер с произвольной схемой чередования.
    
    Алгоритм:
    1. Находим схему чередования длин (период)
    2. Для каждой позиции в периоде собираем строки и ищем лучший размер
    3. Если размер везде одинаковый — возвращаем результат
    
    Возвращает dict или None если разностопность не обнаружена / не лучше единого.
    """
    patterns = [p for p in patterns if p]
    if len(patterns) < 4:
        return None
    
    scheme = find_repetition_scheme(patterns)
    if scheme is None:
        return None
    
    period = len(scheme)
    
    # Для каждой позиции в периоде собираем строки
    position_patterns = {i: [] for i in range(period)}
    for i, pattern in enumerate(patterns):
        position_patterns[i % period].append(pattern)
    
    # Анализируем каждую позицию
    position_results = {}
    for pos, pos_pats in position_patterns.items():
        if not pos_pats:
            continue
        candidates = analyse_meter(pos_pats)
        if candidates:
            position_results[pos] = candidates[0]
    
    if not position_results:
        return None
    
    # Проверяем что размер одинаковый во всех позициях
    meters = [r['meter'] for r in position_results.values()]
    if len(set(meters)) > 1:
        return None  # разные размеры — слишком сложно, отдаём на ручную разметку
    
    meter = meters[0]
    
    # Собираем стопности по позициям
    feet_by_pos = [position_results[i]['feet'] for i in range(period)]
    
    # Если все стопности одинаковые — это не разностопность
    if len(set(feet_by_pos)) == 1:
        return None
    
    combined_score = sum(position_results[i]['score'] for i in range(period)) / period
    
    return {
        'meter':         meter,
        'feet_by_pos':   feet_by_pos,
        'period':        period,
        'score':         combined_score,
        'position_results': position_results,
    }



def verdict(candidates: list[dict], coverage: float, patterns: list[list[int]]) -> dict:
    if not candidates:
        return {
            'result':     'не определено',
            'confidence': 'нет данных',
            'score':      0.0,
            'top':        [],
        }
    
    best          = candidates[0]
    score         = best['score']
    adjusted_score = score * (0.5 + 0.5 * coverage)
    gap = score - candidates[1]['score'] if len(candidates) > 1 else 1.0
    
    # Ищем разностопный вариант
    complex_split = analyse_meter_complex(patterns)
    
    use_complex = (
        complex_split is not None
        and complex_split['score'] > score + 0.04
    )
    
    if use_complex:
        meter      = complex_split['meter']
        feet_by_pos = complex_split['feet_by_pos']
        
        # Схлопываем одинаковые соседние стопности для красоты
        # [6,6,6,4] → "6+6+6+4", [6,4,6,4] → "6+4"
        # Если период [A,A,B] — показываем полностью
        # Если период [A,B] — показываем как A+B
        feet_str  = '+'.join(str(f) for f in feet_by_pos)
        meter_str = f"{meter} {feet_str}-стопный"
        
        split_score    = complex_split['score']
        adjusted_split = split_score * (0.5 + 0.5 * coverage)
        
        if adjusted_split >= CONFIDENT_THRESHOLD:
            confidence = 'уверенно'
        elif adjusted_split >= POSSIBLE_THRESHOLD:
            confidence = 'вероятно'
        else:
            confidence = 'неуверенно — проверьте вручную'
        
        return {
            'result':     meter_str,
            'confidence': confidence,
            'score':      round(split_score, 3),
            'coverage':   round(coverage, 3),
            'top':        [
                f"{c['meter']} {c['feet']}-ст. (score={c['score']:.2f})"
                for c in candidates[:3]
            ],
        }
    
    # Иначе единый размер
    meter_str = f"{best['meter']} {best['feet']}-стопный"
    
    if adjusted_score >= CONFIDENT_THRESHOLD and gap >= 0.05:
        confidence = 'уверенно'
    elif adjusted_score >= POSSIBLE_THRESHOLD:
        confidence = 'вероятно'
    else:
        confidence = 'неуверенно — проверьте вручную'
    
    return {
        'result':     meter_str,
        'confidence': confidence,
        'score':      round(score, 3),
        'coverage':   round(coverage, 3),
        'top':        [
            f"{c['meter']} {c['feet']}-ст. (score={c['score']:.2f})"
            for c in candidates[:3]
        ],
    }

def check_length_consistency(patterns: list[list[int]], 
                              tolerance: int = 2,
                              outlier_ratio: float = 0.10) -> tuple[bool, str]:
    """
    tolerance     — допустимое отклонение от медианы в слогах
    outlier_ratio — доля выбросов сверх которой сигнализируем (0.10 = 10%)
    """
    lengths = [len(p) for p in patterns if p]
    if not lengths:
        return True, ''
    
    median   = sorted(lengths)[len(lengths) // 2]
    outliers = [l for l in lengths if abs(l - median) > tolerance]
    
    if not outliers:
        return True, ''
    
    ratio = len(outliers) / len(lengths)
    if ratio < outlier_ratio:
        return True, ''  # выбросов мало — игнорируем
    
    length_counts = Counter(lengths)
    lengths_str   = ', '.join(f"{l} сл.×{c}" for l, c in sorted(length_counts.items()))
    return False, f"неоднородные строки ({lengths_str})"


# ─────────────────────────────────────────────
# 5. Обработка одного файла
# ─────────────────────────────────────────────

def process_file(filepath: Path) -> dict:
    """Читает файл, анализирует, возвращает словарь с результатами."""
    try:
        text = filepath.read_text(encoding='utf-8')
    except Exception as e:
        return {'file': filepath.name, 'error': str(e)}
    
    lines = text.splitlines()
    # Убираем пустые строки
    lines = [clean_line(l) for l in lines]
    lines = [l for l in lines if l]
    
    if not lines:
        return {
            'file':       filepath.name,
            'result':     'файл пустой',
            'confidence': '—',
            'score':      None,
            'coverage':   None,
            'top_3':      '—',
            'n_lines':    0,
        }
    
    patterns  = []
    coverages = []
    
    for line in lines:
        pattern, cov = accent_line(line)
        if pattern:
            patterns.append(pattern)
            coverages.append(cov)
    
    avg_coverage = sum(coverages) / len(coverages) if coverages else 0.0
    
    candidates = analyse_meter(patterns)
    v          = verdict(candidates, avg_coverage, patterns)
    consistent, note = check_length_consistency(patterns)
    
    return {
        'file':       filepath.name,
        'result':     v['result'],
        'confidence': v['confidence'],
        'score':      v['score'],
        'coverage':   v.get('coverage', 0.0),
        'top_3':      ' | '.join(v['top']),
        'n_lines':    len(lines),
        'note':       note,
    }


# ─────────────────────────────────────────────
# 6. Главная функция
# ─────────────────────────────────────────────

def process_folder(folder: str, output_csv: str = 'results.csv') -> None:
    folder_path = Path(folder)
    
    if not folder_path.exists() or not folder_path.is_dir():
        print(f"Папка не найдена: {folder}")
        return
    
    txt_files = sorted(folder_path.glob('*.txt'))
    
    if not txt_files:
        print("В папке нет .txt файлов")
        return
    
    print(f"Найдено файлов: {len(txt_files)}")
    
    results = []
    for filepath in tqdm(txt_files, desc='Анализ'):
        result = process_file(filepath)
        results.append(result)
        # Печатаем вердикт сразу, не дожидаясь конца
        print(f"  {result['file']}: {result.get('result','?')} [{result.get('confidence','?')}]")
    
    df = pd.DataFrame(results, columns=[    'file', 'result', 'confidence', 'score', 'coverage', 'top_3', 'n_lines', 'note'])
    
    output_xlsx = output_csv.replace('.csv', '.xlsx')

    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"Таблица сохранена: {output_csv}")

    df.to_excel(output_xlsx, index=False)
    print(f"Таблица сохранена: {output_xlsx}")
    print(df.to_string(index=False))


# ─────────────────────────────────────────────
# Запуск
# ─────────────────────────────────────────────

def debug_file(filepath: str) -> None:
    """Подробный вывод для отладки одного файла."""
    path = Path(filepath)
    text = path.read_text(encoding='utf-8')
    
    lines = text.splitlines()
    lines = [clean_line(l) for l in lines]
    lines = [l for l in lines if l]
    
    print("=" * 60)
    print(f"Файл: {path.name}")
    print("=" * 60)
    
    patterns  = []
    coverages = []
    
    for line in lines:
        pattern, cov = accent_line(line)
        
        # Показываем что ruaccent сделал со строкой
        try:
            accented = accentizer.process_all(line)
        except Exception:
            accented = line
            
        print(f"\nСтрока : {line}")
        print(f"Акценты: {accented}")
        print(f"Паттерн: {pattern}  (длина {len(pattern)})")
        print(f"Покрытие: {cov:.2f}")
        
        if pattern:
            patterns.append(pattern)
            coverages.append(cov)
    
    print("\n" + "=" * 60)
    print("ТОП-10 КАНДИДАТОВ:")
    print("=" * 60)
    
    candidates = analyse_meter(patterns)
    for c in candidates[:10]:
        print(
            f"  {c['meter']:12} {c['feet']}-стопный"
            f"  score={c['score']:.3f}"
            f"  min_score={c['min_score']:.3f}"
            f"  anacrusis={c['anacrusis']}"
            f"  template_len={len(c['template'])}"
        )
    
    avg_coverage = sum(coverages) / len(coverages) if coverages else 0.0
    v = verdict(candidates, avg_coverage, patterns)    
    print(f"\nВЕРДИКТ: {v['result']} [{v['confidence']}]  score={v['score']}")


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        if sys.argv[1] == '--debug':
            debug_file(sys.argv[2])
        else:
            folder = sys.argv[1]
            output = sys.argv[2] if len(sys.argv) > 2 else 'results.csv'
            process_folder(folder, output)

