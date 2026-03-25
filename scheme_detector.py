import os
import re
import sys
from pathlib import Path
from collections import Counter
from math import gcd
from functools import reduce

import pymorphy3
import openpyxl
from openpyxl.styles import PatternFill, Font, Alignment

morph = pymorphy3.MorphAnalyzer()

# ============================================================
# ФОНЕТИКА
# ============================================================

VOWELS = set('аеёиоуыэюя')

PHONETIC_RULES = [
    (r'тся$',  'цца'),
    (r'ться$', 'цца'),
    (r'тся',   'цца'),
    (r'ться',  'цца'),
    (r'сч',  'щ'),
    (r'зч',  'щ'),
    (r'жч',  'щ'),
    (r'здч', 'щ'),
    (r'стч', 'щ'),
    (r'стн', 'сн'),
    (r'стл', 'сл'),
    (r'здн', 'зн'),
    (r'рдц', 'рц'),
    (r'лнц', 'нц'),
    (r'нн', 'н'),
    (r'сс', 'с'),
    (r'лл', 'л'),
    (r'б$', 'п'),
    (r'в$', 'ф'),
    (r'г$', 'к'),
    (r'д$', 'т'),
    (r'ж$', 'ш'),
    (r'з$', 'с'),
    (r'го$', 'во'),
    (r'ъ', ''),
    (r'ь', ''),
    (r'ё', 'о'),
]


def to_phonetic(word: str) -> str:
    result = re.sub(r'[^а-яё]', '', word.lower())
    for pattern, replacement in PHONETIC_RULES:
        result = re.sub(pattern, replacement, result)
    return result


# ============================================================
# УДАРЕНИЕ
# ============================================================

def get_stress_index(word: str) -> int:
    word = re.sub(r'[^а-яё]', '', word.lower())
    if not word:
        return 0
    vowel_positions = [i for i, c in enumerate(word) if c in VOWELS]
    n = len(vowel_positions)
    if n <= 1:
        return 0
    for v_idx, char_idx in enumerate(vowel_positions):
        if word[char_idx] == 'ё':
            return v_idx
    stress = _stress_from_pymorphy(word, n)
    if stress is not None:
        return stress
    stress = _stress_by_ending(word, n)
    if stress is not None:
        return stress
    return max(0, n - 2)


def _stress_from_pymorphy(word: str, n_vowels: int) -> int | None:
    try:
        parses = morph.parse(word)
        if not parses:
            return None
        tag = str(parses[0].tag)

        if 'VERB' in tag or 'INFN' in tag:
            # Инфинитивы
            if re.search(r'(ить|ать|еть|оть|уть|ять)$', word):
                return n_vowels - 1

            # Глаголы 3л. наст./буд. времени
            if re.search(r'(ит|ат|ят|ет|ют|ут)$', word):
                return n_vowels - 1

            # Прошедшее время муж. рода: сковал, любил, ушёл
            # Правило: если основа односложная → ударение на окончании
            # думал, видел, слышал → основа многосложная → предпоследний
            if re.search(r'(ал|ял|ил|ыл|ел|ул)$', word):
                stem = re.sub(r'(ал|ял|ил|ыл|ел|ул)$', '', word)
                stem_vowels = sum(1 for c in stem if c in VOWELS)
                if stem_vowels <= 1:
                    # сков-ал, люб-ил, зв-ал → последний слог
                    return n_vowels - 1
                else:
                    # ду-мал, ви-дел, слы-шал → предпоследний
                    return max(0, n_vowels - 2)

            # Прошедшее время жен./ср. рода и мн. числа → предпоследний
            if re.search(r'(ала|яла|ило|или|ыла|ела)$', word):
                return max(0, n_vowels - 2)

            if 'PRTF' in tag or 'PRTS' in tag:
                return max(0, n_vowels - 2)

            return max(0, n_vowels - 2)

        if 'NOUN' in tag:
            if re.search(r'(ой|ей|ам|ям|ах|ях|ом|ем|ов|ев)$', word):
                return n_vowels - 1
            # Существительные с ударением на последнем слоге
            # приют, уют, салют, верблюд, народ, урод и т.п.
            # Признак: оканчиваются на согласный, pymorphy говорит NOUN
            # Эвристика: если последняя гласная — не типичное безударное окончание
            if re.search(r'(ют|ут|уд|от|од|ёт|ид|ит|ат|яд)$', word):
                return n_vowels - 1
            return max(0, n_vowels - 2)

        if 'ADJF' in tag or 'ADJS' in tag:
            if re.search(r'(ой$|ий$|ый$|ей$)', word):
                return n_vowels - 1
            if re.search(r'(уч|юч|ач|яч|еч|ич|ок|ек|ён)$', word):
                return n_vowels - 1
            return max(0, n_vowels - 2)

    except Exception:
        pass
    return None



def _stress_by_ending(word: str, n_vowels: int) -> int | None:
    last_stressed = [
        r'(ить|ать|еть|оть|уть|ять|ыть)$',
        r'(ой|ей)$',
        r'(ам|ям|ах|ях|ом|ем|ём)$',
        r'(ов|ев)$',
        r'(уч|юч|ач|яч|еч|ич)$',   # летуч, горюч, богач, трескуч
        r'его$',
        r'(ого|ому)$',
        r'нет$',
        r'(?<=[а-яё])(ет|ит|ат|ют|ут)$',  # шумит, осенит
    ]
    for p in last_stressed:
        if re.search(p, word):
            return n_vowels - 1

    penult_stressed = [
        r'(ость|изна)$',
        r'(ение|ание|овый|евый)$',
        r'(ский|цкий|ный|ний)$',
        r'(ально|ельно|ично)$',
        r'(ает|яет|ует|ают|яют)$',
        r'(ала|яла|ила|ыла)$',
        r'(анно|енно|янно)$',
        r'(ане|яне|ани|яни)$',
    ]
    for p in penult_stressed:
        if re.search(p, word):
            return max(0, n_vowels - 2)

    return None

def get_rhyme_part(word: str) -> str:
    word_clean = re.sub(r'[^а-яё]', '', word.lower())
    if not word_clean:
        return ''
    vowel_positions = [i for i, c in enumerate(word_clean) if c in VOWELS]
    if not vowel_positions:
        return to_phonetic(word_clean)
    stress_v_idx = min(get_stress_index(word_clean), len(vowel_positions) - 1)
    cut_from = vowel_positions[stress_v_idx]
    return to_phonetic(word_clean[cut_from:])


# ============================================================
# СРАВНЕНИЕ РИФМ
# ============================================================

SOUND_GROUPS = [
    {'а', 'я'}, {'о', 'е', 'ё'}, {'и', 'ы', 'е'},
    {'у', 'ю'}, {'ш', 'ж'}, {'с', 'з'},
    {'к', 'г'}, {'т', 'д'}, {'п', 'б'},
    {'ф', 'в'}, {'ч', 'щ'},
]


def sounds_similar(c1: str, c2: str) -> bool:
    if c1 == c2:
        return True
    for group in SOUND_GROUPS:
        if c1 in group and c2 in group:
            return True
    return False


def _similarity(end1: str, end2: str) -> float:
    if not end1 or not end2:
        return 0.0
    if end1 == end2:
        return 1.0

    stressed1    = end1[0]
    stressed2    = end2[0]
    post_stress1 = end1[1:]
    post_stress2 = end2[1:]

    # Случай 1: заударные части совпадают полностью
    # сия/твоя → post='я'=='я'
    if post_stress1 and post_stress2 and post_stress1 == post_stress2:
        if stressed1 == stressed2:
            return 1.0
        elif sounds_similar(stressed1, stressed2):
            return 0.9
        else:
            return 0.8

    # Случай 2: нет заударной части у обоих (мужская рифма)
    # луч/луч, ит/ит
    if not post_stress1 and not post_stress2:
        if stressed1 == stressed2:
            return 1.0
        elif sounds_similar(stressed1, stressed2):
            return 0.7
        return 0.0

    # Случай 3: одно окончание является суффиксом другого
    # унал/ал  → 'унал'.endswith('ал') → True
    # онил/ил  → 'онил'.endswith('ил') → True
    # ечал/ал  → 'ечал'.endswith('ал') → True
    # кунал/ал → 'кунал'.endswith('ал') → True
    short, long = (
        (end1, end2) if len(end1) <= len(end2) else (end2, end1)
    )
    if long.endswith(short):
        return 0.85

    # Случай 4: частичное совпадение заударных частей
    # Сравниваем заударные части между собой
    if post_stress1 and post_stress2:
        # Одна заударная является суффиксом другой
        short_post = post_stress1 if len(post_stress1) <= len(post_stress2) else post_stress2
        long_post  = post_stress2 if len(post_stress1) <= len(post_stress2) else post_stress1
        if long_post.endswith(short_post) and len(short_post) >= 2:
            if stressed1 == stressed2:
                return 0.9
            elif sounds_similar(stressed1, stressed2):
                return 0.8
            else:
                return 0.7

    # Случай 5: общий — считаем совпадение с конца
    max_len = max(len(end1), len(end2))
    score   = 0.0
    for c1, c2 in zip(reversed(end1), reversed(end2)):
        if c1 == c2:
            score += 1.0
        elif sounds_similar(c1, c2):
            score += 0.5
        else:
            break

    base = score / max_len

    if stressed1 == stressed2:
        base = min(1.0, base + 0.3)
    elif sounds_similar(stressed1, stressed2):
        base = min(1.0, base + 0.15)

    diff    = abs(len(end1) - len(end2))
    min_len = min(len(end1), len(end2))
    if min_len >= 3 and diff >= 2:
        if diff >= 4:
            base *= 0.7
        elif diff == 3:
            base *= 0.85
        else:
            base *= 0.93

    return min(1.0, base)




def _same_lemma(w1: str, w2: str) -> bool:
    try:
        l1 = {p.normal_form for p in morph.parse(w1)}
        l2 = {p.normal_form for p in morph.parse(w2)}
        return bool(l1 & l2)
    except Exception:
        return False


def rhyme_score(word1: str, word2: str) -> float:
    w1 = re.sub(r'[^а-яё]', '', word1.lower())
    w2 = re.sub(r'[^а-яё]', '', word2.lower())
    if not w1 or not w2 or w1 == w2:
        return 0.0
    if _same_lemma(w1, w2):
        return 0.15
    end1 = get_rhyme_part(w1)
    end2 = get_rhyme_part(w2)
    if not end1 or not end2:
        return 0.0
    if end1 == end2:
        return 1.0
    return _similarity(end1, end2)


def do_rhyme(word1: str, word2: str, threshold: float = 0.55) -> tuple[bool, float]:
    score = rhyme_score(word1, word2)
    return score >= threshold, score


# ============================================================
# ФИЛЬТРАЦИЯ СТРОК
# ============================================================

IGNORE_LINE_PATTERNS = [
    r'^\s*$',
    r'^\s*[IVXLCDM]+\.?\s*$',
    r'^\s*\d+\.?\s*$',
    r'^\s*[*\-–—=~_]+\s*$',
    r'^\s*[\W\d]+\s*$',
]
IGNORE_RE = re.compile('|'.join(IGNORE_LINE_PATTERNS), re.IGNORECASE)


def is_content_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if not re.search(r'[а-яёА-ЯЁ]{2,}', stripped):
        return False
    if IGNORE_RE.match(stripped):
        return False
    return True


def get_last_word(line: str) -> str:
    words = re.findall(r'[а-яёА-ЯЁ]+', line)
    return words[-1].lower() if words else ''


def get_all_lines(text: str) -> list[str]:
    return [l.strip() for l in text.splitlines() if is_content_line(l)]


def get_all_lines_with_meta(text: str) -> list[dict]:
    result = []
    for line_num, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        content = is_content_line(stripped)
        result.append({
            'text': stripped,
            'is_content': content,
            'last_word': get_last_word(stripped) if content else '',
            'line_num': line_num,
        })
    return result


# ============================================================
# РАЗБИВКА НА СТРОФЫ
# ============================================================

def split_by_empty_lines(text: str) -> list[list[str]]:
    """
    Разбить на строфы по пустым строкам.
    Возвращает список строф, каждая строфа — список содержательных строк.
    """
    stanzas: list[list[str]] = []
    current: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if is_content_line(stripped):
            current.append(stripped)
        else:
            if current:
                stanzas.append(current)
                current = []

    if current:
        stanzas.append(current)

    return stanzas


def text_has_stanza_breaks(text: str) -> bool:
    """
    Есть ли в тексте реальные разбивки на строфы.
    Критерий: пустые строки между блоками содержательных строк,
    причём блоки примерно одинакового размера.
    """
    stanzas = split_by_empty_lines(text)

    # Меньше двух строф — нет смысла говорить о разбивке
    if len(stanzas) < 2:
        return False

    # Все блоки должны быть >= 2 строк
    if any(len(s) < 2 for s in stanzas):
        return False

    sizes = [len(s) for s in stanzas]

    # Проверяем однородность размеров
    # Допускаем что последняя строфа может быть другого размера (хвост)
    main_sizes = sizes[:-1] if len(sizes) > 2 else sizes
    if not main_sizes:
        return False

    most_common_size = Counter(main_sizes).most_common(1)[0][0]
    consistent = sum(1 for s in main_sizes if s == most_common_size)

    return consistent / len(main_sizes) >= 0.6


# ============================================================
# ОПРЕДЕЛЕНИЕ РАЗМЕРА СТРОФЫ ПО РИФМАМ
# ============================================================

def detect_stanza_size_by_rhymes(words: list[str], threshold: float = 0.55) -> int:
    """
    Определяет размер строфы анализируя дистанции между рифмующимися строками.

    Алгоритм:
    1. Находим все рифмующиеся пары (i, j) с j-i <= 8
    2. Строим распределение дистанций
    3. Для каждого кандидата на размер строфы считаем
       насколько хорошо рифменные дистанции «вписываются» в этот размер:
       пара (i,j) вписывается если они в одной строфе,
       т.е. i//size == j//size
    4. Выбираем размер с максимальным процентом «вписавшихся» пар
    """
    n = len(words)
    if n < 4:
        return n

    # Все рифмующиеся пары
    rhyme_pairs: list[tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, min(i + 9, n)):
            sc = rhyme_score(words[i], words[j])
            if sc >= threshold:
                rhyme_pairs.append((i, j, sc))

    if not rhyme_pairs:
        return 4

    best_size  = 4
    best_score = -1.0

    for size in [2, 3, 4, 5, 6, 8]:
        if size > n // 2:
            continue

        within = 0.0   # сумма весов пар внутри строфы
        across = 0.0   # сумма весов пар пересекающих границу

        for i, j, sc in rhyme_pairs:
            if i // size == j // size:
                within += sc
            else:
                across += sc

        total = within + across
        if total == 0:
            continue

        # Доля рифм внутри строфы (хотим максимизировать)
        ratio = within / total

        # Штраф: если почти все рифмы внутри — могло получиться случайно
        # при маленьком size. Нормируем на размер строфы.
        # Бонус за популярные размеры
        popularity = {4: 0.05, 6: 0.04, 8: 0.02, 3: 0.01, 2: 0.0, 5: 0.0}
        final = ratio + popularity.get(size, 0.0)

        if final > best_score:
            best_score = final
            best_size  = size

    return best_size


# ============================================================
# СХЕМА ДЛЯ СТРОФЫ
# ============================================================

def scheme_for_stanza(words: list[str], threshold: float = 0.55) -> str:
    """
    Определение схемы строфы.
    
    Ключевое правило: группа формируется вокруг ЛУЧШЕЙ рифмы.
    Используем жадный алгоритм по убыванию силы рифмы.
    """
    n = len(words)
    if n == 0:
        return ''

    # Собираем все рифмующиеся пары с оценками
    pairs: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            sc = rhyme_score(words[i], words[j])
            if sc >= threshold:
                pairs.append((sc, i, j))

    # Сортируем по убыванию оценки — сильные рифмы получают приоритет
    pairs.sort(key=lambda x: -x[0])

    assigned    = [-1] * n
    group_count = 0

    # Жадно назначаем группы начиная с сильнейших рифм
    for sc, i, j in pairs:
        if assigned[i] == -1 and assigned[j] == -1:
            # Оба свободны — новая группа
            assigned[i] = group_count
            assigned[j] = group_count
            group_count += 1
        elif assigned[i] != -1 and assigned[j] == -1:
            # i уже в группе — добавляем j в ту же группу
            # НО только если i не имеет другой рифмы в той же группе
            # на той же позиции (чтобы не объединять разные рифмы)
            assigned[j] = assigned[i]
        elif assigned[i] == -1 and assigned[j] != -1:
            assigned[i] = assigned[j]
        # Оба уже назначены — ничего не делаем

    # Одиночки получают собственные группы
    for i in range(n):
        if assigned[i] == -1:
            assigned[i] = group_count
            group_count += 1

    # Строим схему
    label_chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    group_to_label: dict[int, str] = {}
    result = []
    for gid in assigned:
        if gid not in group_to_label:
            idx = len(group_to_label)
            group_to_label[gid] = label_chars[idx] if idx < len(label_chars) else '?'
        result.append(group_to_label[gid])

    return ''.join(result)



def schemes_compatible(s1: str, s2: str) -> bool:
    """
    Схемы совместимы если одна могла получиться из другой
    из-за незамеченной или ложной рифмы.
    """
    if s1 == s2:
        return True
    if len(s1) != len(s2):
        return False

    n    = len(s1)
    diffs = [i for i in range(n) if s1[i] != s2[i]]

    # Ноль отличий — уже обработано выше
    if not diffs:
        return True

    # Для каждого отличия проверяем что буква в s2
    # является "одиночкой" — встречается только в позициях из diffs
    def is_singleton_diff(scheme: str, pos: int) -> bool:
        ch = scheme[pos]
        occurrences = [i for i in range(len(scheme)) if scheme[i] == ch]
        return all(i in diffs for i in occurrences)

    if len(diffs) == 1:
        # Одно отличие — достаточно что буква одиночка в любой из схем
        pos = diffs[0]
        return is_singleton_diff(s1, pos) or is_singleton_diff(s2, pos)

    if len(diffs) == 2:
        pos1, pos2 = diffs
        # Оба отличия должны быть одиночками
        both_singleton = (
            (is_singleton_diff(s1, pos1) or is_singleton_diff(s2, pos1)) and
            (is_singleton_diff(s1, pos2) or is_singleton_diff(s2, pos2))
        )
        if both_singleton:
            return True

        # Специальный случай для 8-строчных строф:
        # если обе схемы имеют одинаковую первую половину
        # и отличаются только во второй — это вариации одной схемы
        if n == 8:
            half = n // 2
            first_half_same = all(s1[i] == s2[i] for i in range(half))
            if first_half_same:
                # Первые 4 строки совпадают — считаем совместимыми
                # (вторая половина могла быть определена по-разному)
                return True

        return False

    # Больше 2 отличий — несовместимы
    return False


def dominant_scheme(schemes: list[str]) -> tuple[str, float]:
    if not schemes:
        return '', 0.0
    if len(schemes) == 1:
        return schemes[0], 1.0

    counts = Counter(schemes)

    best_scheme = ''
    best_count  = 0
    best_exact  = 0

    for candidate in counts:
        compatible_count = sum(
            cnt for scheme, cnt in counts.items()
            if schemes_compatible(candidate, scheme)
        )
        exact_count = counts[candidate]

        if (compatible_count > best_count or
            (compatible_count == best_count and exact_count > best_exact)):
            best_count  = compatible_count
            best_exact  = exact_count
            best_scheme = candidate

    confidence = best_count / len(schemes)
    return best_scheme, confidence


# ============================================================
# ГЛАВНЫЙ АНАЛИЗ
# ============================================================

def analyze_poem(lines: list[str], threshold: float = 0.55) -> dict:
    """
    Анализ стихотворения.

    Стратегия:
    - Если текст пришёл уже разбитый на строфы (список списков) — используем это
    - Если список строк — определяем размер строфы по рифмам
    """
    words = [get_last_word(line) for line in lines]
    n = len(words)

    if n == 0:
        return _empty_result()

    stanza_size = detect_stanza_size_by_rhymes(words, threshold)
    stanzas     = _split_into_stanzas(lines, stanza_size)

    return _analyze_stanzas(stanzas, stanza_size, threshold)


def analyze_poem_with_breaks(
    stanzas: list[list[str]],
    threshold: float = 0.55,
) -> dict:
    """
    Анализ когда строфы уже известны из разбивки текста.
    """
    if not stanzas:
        return _empty_result()

    # Определяем доминирующий размер строфы из реальных строф
    sizes = [len(s) for s in stanzas]
    stanza_size = Counter(sizes).most_common(1)[0][0]

    return _analyze_stanzas(stanzas, stanza_size, threshold)


def _split_into_stanzas(lines: list[str], size: int) -> list[list[str]]:
    """Нарезать список строк на строфы заданного размера."""
    stanzas = []
    for start in range(0, len(lines), size):
        stanza = lines[start:start + size]
        if stanza:
            stanzas.append(stanza)
    return stanzas


def _analyze_stanzas(
    stanzas: list[list[str]],
    stanza_size: int,
    threshold: float,
) -> dict:
    """Общая логика анализа когда строфы уже разбиты."""
    all_lines:  list[str] = []
    all_words:  list[str] = []
    stanza_schemes: list[str] = []

    per_line: list[tuple[str, str, str, int]] = []

    for stanza_idx, stanza in enumerate(stanzas):
        words   = [get_last_word(l) for l in stanza]
        scheme  = scheme_for_stanza(words, threshold)

        # Неполная последняя строфа — помечаем особо
        if len(stanza) < stanza_size and stanza_idx == len(stanzas) - 1:
            # Всё равно добавляем, но не учитываем в доминирующей схеме
            pass
        else:
            stanza_schemes.append(scheme)

        for line, word, letter in zip(stanza, words, scheme):
            per_line.append((line, word, letter, stanza_idx + 1))
            all_lines.append(line)
            all_words.append(word)

    poem_scheme, confidence = dominant_scheme(stanza_schemes)

    rhyme_pairs = _collect_rhyme_pairs(per_line)

    needs_review = _poem_needs_review(poem_scheme, confidence, stanza_schemes)

    return {
        'scheme':         poem_scheme,
        'scheme_type':    classify(poem_scheme),
        'confidence':     confidence,
        'needs_review':   needs_review,
        'stanza_size':    stanza_size,
        'n_stanzas':      len(stanza_schemes),
        'stanza_schemes': stanza_schemes,
        'rhyme_pairs':    rhyme_pairs,
        'per_line':       per_line,
        'n_lines':        len(all_lines),
    }


def _collect_rhyme_pairs(per_line: list[tuple[str, str, str, int]]) -> str:
    letter_words: dict[str, list[str]] = {}
    for _line, word, letter, _stanza in per_line:
        if word:
            letter_words.setdefault(letter, []).append(word)

    pairs = []
    for letter in sorted(letter_words.keys()):
        seen:   set[str]  = set()
        unique: list[str] = []
        for w in letter_words[letter]:
            if w not in seen:
                seen.add(w)
                unique.append(w)
        if len(unique) > 1:
            pairs.append(f"{letter}: {', '.join(unique[:4])}")

    return '; '.join(pairs)


def _poem_needs_review(
    scheme: str,
    confidence: float,
    stanza_schemes: list[str],
) -> bool:
    if not scheme:
        return True
    if scheme not in KNOWN_SCHEMES:
        return True
    
    # Считаем долю совместимых строф (не точных совпадений)
    if stanza_schemes:
        compatible = sum(
            1 for s in stanza_schemes
            if schemes_compatible(scheme, s)
        )
        compatible_ratio = compatible / len(stanza_schemes)
        if compatible_ratio < 0.6:
            return True
    
    # Уверенность ниже порога
    if confidence < 0.5:
        return True
    
    return False



def _empty_result() -> dict:
    return {
        'scheme': '—', 'scheme_type': '—',
        'confidence': 0.0, 'needs_review': True,
        'stanza_size': 0, 'n_stanzas': 0,
        'stanza_schemes': [],
        'rhyme_pairs': '', 'per_line': [], 'n_lines': 0,
    }


# ============================================================
# КЛАССИФИКАЦИЯ
# ============================================================

KNOWN_SCHEMES: dict[str, str] = {
    # 2 строки
    'AA': 'парная (куплет)',
    'AB': 'белый стих',
    # 3 строки
    'AAA': 'монорим',
    'ABA': 'терцина',
    'AAB': 'частичная',
    'ABB': 'частичная',
    'ABC': 'белый стих',
    # 4 строки
    'AABB': 'парная',
    'ABAB': 'перекрёстная',
    'ABBA': 'кольцевая',
    'AAAA': 'монорим',
    'ABCB': 'перекрёстная частичная',
    'ABBB': 'монорим частичный',
    'AAAB': 'монорим частичный',
    'ABCC': 'частичная парная',
    'AABC': 'частичная',
    'ABBC': 'частичная кольцевая',
    'ABAC': 'частичная перекрёстная',
    'ABCD': 'белый стих',
    # 5 строк
    'AABBA': 'лимерик',
    'ABABB': 'перекрёстная расширенная',
    'AABAB': 'смешанная',
    'ABCBC': 'частичная перекрёстная',
    'ABCBD': 'частичная перекрёстная',  # ← добавили
    'ABCDE': 'белый стих',              # ← добавили
    # 6 строк
    'ABABCC': 'шекспировская (6 строк)',
    'AABCCB': 'секстина',
    'ABABAB': 'перекрёстная',
    'AABBCC': 'парная',
    'ABCABC': 'перекрёстная расширенная',
    'ABBACC': 'смешанная',
    'ABCDEF': 'белый стих',             # ← добавили
    'AABBAA': 'частичная парная',       # ← добавили
    # 8 строк
    'ABABABCC': 'октава',
    'ABBAABBA': 'кольцевая',
    'AABBCCDD': 'парная',
    'ABABABAB': 'перекрёстная',
    'ABABCDCD': 'онегинская (вариант)', # ← добавили
    'ABABCDDC': 'спенсерова/смешанная', # ← добавили
    'ABABCCDD': 'смешанная',            # ← добавили
    'ABBACDDC': 'смешанная',            # ← добавили
    'ABBACDCD': 'смешанная',            # ← добавили
    'ABCDEFGH': 'белый стих',           # ← добавили
    'AABBCCAA': 'частичная парная',     # ← добавили
}


def classify(scheme: str) -> str:
    return KNOWN_SCHEMES.get(scheme, 'нестандартная')


# ============================================================
# ОБРАБОТКА ФАЙЛА
# ============================================================

def process_file(filepath: Path) -> dict:
    text = None
    for enc in ('utf-8', 'utf-8-sig', 'cp1251', 'latin-1'):
        try:
            text = filepath.read_text(encoding=enc)
            break
        except (UnicodeDecodeError, OSError):
            continue

    if text is None:
        return {'file': filepath.name, 'error': 'Не удалось прочитать файл'}

    all_lines_meta = get_all_lines_with_meta(text)

    if text_has_stanza_breaks(text):
        # Текст разбит на строфы — используем разбивку
        stanzas = split_by_empty_lines(text)
        result  = analyze_poem_with_breaks(stanzas)
        result['split_method'] = 'по пустым строкам'
    else:
        # Сплошной текст — определяем размер строфы по рифмам
        content_lines = [m['text'] for m in all_lines_meta if m['is_content']]
        result = analyze_poem(content_lines)
        result['split_method'] = f'по рифмам (строфа={result.get("stanza_size","?")})'

    if result.get('n_lines', 0) < 2:
        result.update({
            'scheme': '—', 'scheme_type': '—',
            'confidence': '—', 'needs_review': False,
            'notes': 'слишком мало строк',
        })

    result['file']           = filepath.name
    result['notes']          = result.get('notes', '')
    result['confidence']     = f"{result['confidence']:.2f}" if isinstance(result.get('confidence'), float) else result.get('confidence', '—')
    result['all_lines_meta'] = all_lines_meta

    stanza_schemes = result.get('stanza_schemes', [])
    if stanza_schemes:
        scheme_counts   = Counter(stanza_schemes)
        top, top_count  = scheme_counts.most_common(1)[0]
        result['debug'] = {
            'scheme_variety':    len(scheme_counts),   # сколько разных схем в строфах
            'top_scheme_ratio':  top_count / len(stanza_schemes),
            'all_stanza_schemes': dict(scheme_counts),
        }
    return result


# ============================================================
# ЗАПИСЬ XLSX
# ============================================================

def sanitize_for_xlsx(value) -> str:
    """Очищает строку от символов запрещённых в xlsx."""
    if not isinstance(value, str):
        return value
    # Убираем управляющие символы кроме \n и \t
    value = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', value)
    # Убираем некорректные unicode
    value = value.encode('utf-8', errors='ignore').decode('utf-8', errors='ignore')
    return value


def _header_row(ws, headers: list[str]):
    for col, title in enumerate(headers, 1):
        cell = ws.cell(row=1, column=col, value=title)
        cell.fill = PatternFill('solid', fgColor=COLOR_HEADER)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal='center', vertical='center')
    ws.row_dimensions[1].height = 20


def _set_col_widths(ws, widths: list[int]):
    for col, w in enumerate(widths, 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = w


def _row_color(result: dict) -> str:
    if 'error' in result:
        return COLOR_REVIEW
    if 'пропущено' in result.get('notes', ''):
        return COLOR_SKIP
    if result.get('needs_review'):
        return COLOR_REVIEW
    scheme = result.get('scheme', '')
    if scheme in KNOWN_SCHEMES:
        return COLOR_OK
    return COLOR_UNKNOWN


def write_xlsx(all_results: list[dict], output_path: Path):
    try:
        wb = openpyxl.Workbook()

        # --- Лист 1: Сводная ---
        ws_summary = wb.active
        ws_summary.title = 'Сводная'
        _write_summary_sheet(ws_summary, all_results)

        # --- Лист 2: Построчная разметка ---
        ws_lines = wb.create_sheet('Построчная разметка')
        _write_lines_sheet(ws_lines, all_results)

        # --- Лист 3: Требуют проверки ---
        ws_rev = wb.create_sheet('Требуют проверки')
        _write_summary_sheet(ws_rev, [r for r in all_results if r.get('needs_review')])

        # --- Лист 4: Статистика ---
        ws_stat = wb.create_sheet('Статистика')
        _write_stats(ws_stat, all_results)

        wb.save(output_path)
        print(f'Сохранено: {output_path}')

    except Exception as e:
        print(f'Ошибка записи xlsx: {e}')
        try:
            wb2 = openpyxl.Workbook()
            ws  = wb2.active
            ws.title = 'Сводная'
            _write_summary_sheet(ws, all_results)
            fallback = output_path.with_stem(output_path.stem + '_fallback')
            wb2.save(fallback)
            print(f'Сохранён fallback: {fallback}')
        except Exception as e2:
            print(f'Не удалось сохранить fallback: {e2}')


SUMMARY_HEADERS = [
    'Файл', 'Строк', 'Метод разбивки', 'Размер строфы', 'Строф',
    'Схема строфы', 'Тип рифмовки', 'Уверенность',
    'Проверить', 'Схемы по строфам', 'Рифмующиеся слова',
]
SUMMARY_WIDTHS = [40, 7, 22, 14, 7, 14, 28, 13, 10, 35, 55]


def _write_summary_sheet(ws, results: list[dict]):
    _header_row(ws, SUMMARY_HEADERS)

    for row, r in enumerate(results, 2):
        if 'error' in r:
            ws.cell(row=row, column=1,
                    value=sanitize_for_xlsx(r.get('file', '')))
            ws.cell(row=row, column=9,
                    value=sanitize_for_xlsx(f"ОШИБКА: {r['error']}"))
            continue

        needs_review = r.get('needs_review', False)
        scheme       = r.get('scheme', '')
        color = (
            COLOR_REVIEW  if needs_review         else
            COLOR_OK      if scheme in KNOWN_SCHEMES else
            COLOR_UNKNOWN
        )
        fill = PatternFill('solid', fgColor=color)

        stanza_schemes  = r.get('stanza_schemes', [])
        schemes_summary = ', '.join(
            f'{s}×{c}' if c > 1 else s
            for s, c in Counter(stanza_schemes).most_common()
        )

        values = [
            r.get('file', ''),
            r.get('n_lines', ''),
            r.get('split_method', ''),
            r.get('stanza_size', ''),
            r.get('n_stanzas', ''),
            r.get('scheme', ''),
            r.get('scheme_type', ''),
            r.get('confidence', ''),
            'да' if needs_review else 'нет',
            schemes_summary,
            r.get('rhyme_pairs', ''),
        ]

        for col, val in enumerate(values, 1):
            safe_val = sanitize_for_xlsx(val) if isinstance(val, str) else val
            cell = ws.cell(row=row, column=col, value=safe_val)
            cell.fill = fill
            if col in (10, 11):
                cell.alignment = Alignment(wrap_text=True)

    _set_col_widths(ws, SUMMARY_WIDTHS)
    ws.freeze_panes = 'A2'


LINES_HEADERS = [
    'Файл', 'Строка в файле', 'Строфа', 'Буква',
    'Последнее слово', 'Текст строки',
]
LINES_WIDTHS = [40, 14, 8, 8, 22, 65]

LETTER_COLORS = [
    'AED6F1', 'A9DFBF', 'F9E79F', 'F1948A',
    'D7BDE2', 'FAD7A0', 'A3E4D7', 'D5D8DC',
    'FADBD8', 'D6EAF8', 'E8DAEF', 'D5F5E3',
]
COLOR_HEADER  = 'FFD700'
COLOR_OK      = 'C8F0C8'
COLOR_REVIEW  = 'FFB3B3'
COLOR_UNKNOWN = 'FFF3B0'
COLOR_SKIP    = 'DCDCDC'
COLOR_IGNORED = 'EFEFEF'


def _letter_color(letter: str) -> str:
    if not letter or letter in ('?', '—', ''):
        return 'FFFFFF'
    idx = ord(letter.upper()) - ord('A')
    return LETTER_COLORS[idx % len(LETTER_COLORS)]


def _write_lines_sheet(ws, results: list[dict]):
    _header_row(ws, LINES_HEADERS)

    current_row = 2

    for result in results:
        if 'error' in result:
            continue

        filename = sanitize_for_xlsx(result.get('file', ''))
        per_line = result.get('per_line', [])
        all_meta = result.get('all_lines_meta', [])

        # Строим словарь text → (letter, stanza_idx)
        text_to_info: dict[str, tuple[str, int]] = {}
        for line_text, _word, letter, stanza_idx in per_line:
            clean = sanitize_for_xlsx(line_text)
            if clean not in text_to_info:
                text_to_info[clean] = (letter, stanza_idx)

        if all_meta:
            for meta in all_meta:
                line_text = sanitize_for_xlsx(meta.get('text', ''))
                if not line_text:
                    continue

                if meta.get('is_content'):
                    letter, stanza_idx = text_to_info.get(line_text, ('?', 0))
                    color = _letter_color(letter)
                    word  = sanitize_for_xlsx(meta.get('last_word', ''))
                else:
                    letter     = ''
                    stanza_idx = ''
                    color      = COLOR_IGNORED
                    word       = ''

                fill = PatternFill('solid', fgColor=color)
                row_values = [
                    filename,
                    meta.get('line_num', ''),
                    stanza_idx,
                    letter,
                    word,
                    line_text,
                ]
                for col, val in enumerate(row_values, 1):
                    safe_val = sanitize_for_xlsx(val) if isinstance(val, str) else val
                    cell = ws.cell(row=current_row, column=col, value=safe_val)
                    cell.fill = fill
                current_row += 1

        else:
            # Fallback: только per_line без метаданных
            for line_text, word, letter, stanza_idx in per_line:
                fill = PatternFill('solid', fgColor=_letter_color(letter))
                row_values = [
                    filename, '', stanza_idx, letter,
                    sanitize_for_xlsx(word),
                    sanitize_for_xlsx(line_text),
                ]
                for col, val in enumerate(row_values, 1):
                    safe_val = sanitize_for_xlsx(val) if isinstance(val, str) else val
                    cell = ws.cell(row=current_row, column=col, value=safe_val)
                    cell.fill = fill
                current_row += 1

        # Пустая строка-разделитель между стихотворениями
        current_row += 1

    _set_col_widths(ws, LINES_WIDTHS)
    ws.freeze_panes = 'A2'


def _write_stats(ws, all_results: list[dict]):
    valid    = [
        r for r in all_results
        if 'error' not in r and r.get('scheme') not in ('', '—')
    ]
    n_total  = len(valid)
    n_review = sum(1 for r in valid if r.get('needs_review'))
    n_auto   = n_total - n_review

    ws.cell(1, 1, 'Общая статистика').font = Font(bold=True, size=13)

    for row, (label, val) in enumerate([
        ('Стихотворений обработано', n_total),
        ('Определено автоматически', n_auto),
        ('Требуют ручной проверки',  n_review),
        ('Доля авто-разметки',
         f'{n_auto/n_total*100:.1f}%' if n_total else '—'),
    ], 3):
        ws.cell(row, 1, label)
        ws.cell(row, 2, val)

    ws.cell(9,  1, 'Распределение схем').font = Font(bold=True)
    for col, title in enumerate(['Схема', 'Тип', 'Кол-во', '%'], 1):
        ws.cell(10, col, title).font = Font(bold=True)

    scheme_counts: dict[str, int] = {}
    for r in valid:
        s = r.get('scheme', '?')
        scheme_counts[s] = scheme_counts.get(s, 0) + 1

    for row, (scheme, count) in enumerate(
        sorted(scheme_counts.items(), key=lambda x: -x[1]), 11
    ):
        ws.cell(row, 1, sanitize_for_xlsx(scheme))
        ws.cell(row, 2, sanitize_for_xlsx(classify(scheme)))
        ws.cell(row, 3, count)
        ws.cell(row, 4, f'{count/n_total*100:.1f}%' if n_total else '—')

    for col, w in enumerate([15, 30, 12, 10], 1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = w


# ============================================================
# ОТЛАДКА
# ============================================================

def debug_rhyme(word1: str, word2: str):
    w1 = re.sub(r'[^а-яё]', '', word1.lower())
    w2 = re.sub(r'[^а-яё]', '', word2.lower())
    print(f'\n{"="*50}')
    for w in (w1, w2):
        print(f'Слово:       {w}')
        print(f'  фонетика:  {to_phonetic(w)}')
        print(f'  ударение:  гласная №{get_stress_index(w)}')
        print(f'  окончание: {get_rhyme_part(w)}')
    sc = rhyme_score(w1, w2)
    print(f'Оценка: {sc:.3f}  →  {"РИФМА" if sc >= 0.55 else "не рифма"}')
    print('='*50)


def debug_poem(text: str):
    lines = get_all_lines(text)

    if text_has_stanza_breaks(text):
        stanzas = split_by_empty_lines(text)
        result  = analyze_poem_with_breaks(stanzas)
        method  = 'по пустым строкам'
    else:
        result = analyze_poem(lines)
        method = f'по рифмам'

    print(f'\n{"="*60}')
    print(f'Строк: {result["n_lines"]}  |  Метод: {method}')
    print(f'Размер строфы: {result["stanza_size"]}  |  Строф: {result["n_stanzas"]}')
    print(f'Схема строфы:  {result["scheme"]}  →  {result["scheme_type"]}')
    print(f'Уверенность:   {result["confidence"]:.2f}')
    print(f'Схемы строф:   {result["stanza_schemes"]}')
    print()

    prev_stanza = 0
    for line_text, word, letter, stanza_idx in result['per_line']:
        if stanza_idx != prev_stanza:
            if prev_stanza > 0:
                print()
            print(f'  ── Строфа {stanza_idx} ──')
            prev_stanza = stanza_idx
        print(f'  [{letter}]  {word:<20}  {line_text}')

    print()
    print(f'Рифмы: {result["rhyme_pairs"]}')
    print('='*60)


def diagnose_corpus(all_results: list[dict]):
    """
    Подробная диагностика проблем с уверенностью.
    Печатает распределение оценок рифм и причины расхождений схем.
    """
    print('\n=== Диагностика корпуса ===')

    low_conf = [r for r in all_results
                if r.get('needs_review') and 'error' not in r]

    # 1. Распределение оценок рифм по всем парам
    print('\n--- Распределение оценок рифм (все рифмующиеся пары) ---')
    score_buckets = Counter()
    total_pairs   = 0

    for result in all_results:
        if 'error' in result:
            continue
        per_line = result.get('per_line', [])
        words    = [w for _, w, _, _ in per_line if w]

        for i in range(len(words)):
            for j in range(i + 1, min(i + 7, len(words))):
                sc = rhyme_score(words[i], words[j])
                if sc > 0.1:
                    bucket = int(sc * 10) / 10  # округляем до 0.1
                    score_buckets[bucket] += 1
                    total_pairs += 1

    for bucket in sorted(score_buckets.keys()):
        bar = '█' * (score_buckets[bucket] // 5)
        print(f'  {bucket:.1f}: {score_buckets[bucket]:4d}  {bar}')

    # 2. Какие пары рифм программа пропускает (оценка 0.45-0.54)
    print('\n--- Пары на границе порога (score 0.40-0.59) ---')
    border_pairs: list[tuple[float, str, str]] = []

    for result in low_conf[:20]:  # берём первые 20 проблемных
        per_line = result.get('per_line', [])
        words    = [w for _, w, _, _ in per_line if w]
        letters  = [l for _, _, l, _ in per_line]

        for i in range(len(words)):
            for j in range(i + 1, min(i + 7, len(words))):
                sc = rhyme_score(words[i], words[j])
                if 0.40 <= sc < 0.60:
                    border_pairs.append((sc, words[i], words[j]))

    border_pairs.sort(key=lambda x: -x[0])
    for sc, w1, w2 in border_pairs[:30]:
        end1 = get_rhyme_part(w1)
        end2 = get_rhyme_part(w2)
        print(f'  {sc:.3f}  {w1:<15} {w2:<15}  [{end1}] [{end2}]')

    # 3. Анализ расхождений схем по строфам
    print('\n--- Расхождения схем в строфах (топ-20 проблемных файлов) ---')
    for result in sorted(low_conf,
                         key=lambda r: r.get('debug', {})
                                        .get('scheme_variety', 0),
                         reverse=True)[:20]:
        schemes = result.get('stanza_schemes', [])
        counts  = Counter(schemes)
        print(f'  {result["file"][:50]:<50}  '
              f'строфа={result.get("stanza_size","?")}  '
              f'схемы: {dict(counts)}')

    # 4. Какие схемы чаще всего расходятся между строфами
    print('\n--- Частые пары расходящихся схем ---')
    divergence_pairs: Counter = Counter()

    for result in low_conf:
        schemes = result.get('stanza_schemes', [])
        if not schemes:
            continue
        dominant = Counter(schemes).most_common(1)[0][0]
        for s in schemes:
            if s != dominant:
                pair = tuple(sorted([dominant, s]))
                divergence_pairs[pair] += 1

    for pair, cnt in divergence_pairs.most_common(15):
        print(f'  {pair[0]} ↔ {pair[1]}: {cnt}')


def diagnose_abab_failures(all_results: list[dict]):
    """
    Специальная диагностика: находим строфы где схема ABAC/ABCB
    вместо ожидаемого ABAB, и смотрим какие именно рифмы пропускаются.
    """
    print('\n=== Диагностика ABAB→ABAC/ABCB ===')
    
    problem_stanzas = []
    
    for result in all_results:
        if 'error' in result:
            continue
        
        dominant = result.get('scheme', '')
        if dominant != 'ABAB':
            continue
            
        stanza_schemes = result.get('stanza_schemes', [])
        per_line       = result.get('per_line', [])
        stanza_size    = result.get('stanza_size', 4)
        
        # Находим строфы с ABAC или ABCB
        for stanza_idx, scheme in enumerate(stanza_schemes):
            if scheme in ('ABAC', 'ABCB', 'ABCD'):
                start = stanza_idx * stanza_size
                end   = start + stanza_size
                stanza_lines = per_line[start:end]
                
                if len(stanza_lines) == 4:
                    words = [w for _, w, _, _ in stanza_lines]
                    # Показываем оценки всех пар
                    scores = {}
                    for i in range(4):
                        for j in range(i+1, 4):
                            scores[(i,j)] = rhyme_score(words[i], words[j])
                    
                    problem_stanzas.append({
                        'file': result['file'],
                        'stanza_idx': stanza_idx + 1,
                        'scheme': scheme,
                        'words': words,
                        'scores': scores,
                    })
    
    # Показываем первые 20
    for p in problem_stanzas[:20]:
        w = p['words']
        s = p['scores']
        print(f"\n  {p['file'][:45]} строфа {p['stanza_idx']} → {p['scheme']}")
        print(f"  слова: {w}")
        print(f"  0↔1:{s[(0,1)]:.2f}  0↔2:{s[(0,2)]:.2f}  0↔3:{s[(0,3)]:.2f}")
        print(f"  1↔2:{s[(1,2)]:.2f}  1↔3:{s[(1,3)]:.2f}  2↔3:{s[(2,3)]:.2f}")
        # Какая пара должна рифмоваться в ABAB?
        # 0↔2 (A-A) и 1↔3 (B-B)
        print(f"  ABAB нужно: 0↔2={s[(0,2)]:.2f} {'✓' if s[(0,2)]>=0.55 else '✗'}, "
              f"1↔3={s[(1,3)]:.2f} {'✓' if s[(1,3)]>=0.55 else '✗'}")
        

def diagnose_ababcddc_failures(all_results: list[dict]):
    """
    Находим файлы где доминирует ABABCDDC и показываем
    конкретные строфы с другими схемами.
    """
    print('\n=== Диагностика ABABCDDC ===')

    for result in all_results:
        if result.get('scheme') != 'ABABCDDC':
            continue

        stanza_schemes = result.get('stanza_schemes', [])
        per_line       = result.get('per_line', [])
        stanza_size    = result.get('stanza_size', 8)

        # Находим строфы не совпадающие с ABABCDDC
        problem_stanzas = [
            (idx, s) for idx, s in enumerate(stanza_schemes)
            if s != 'ABABCDDC'
        ]

        if not problem_stanzas:
            continue

        print(f'\n{result["file"][:60]}')

        for stanza_idx, scheme in problem_stanzas[:3]:
            start = stanza_idx * stanza_size
            end   = start + stanza_size
            stanza_lines = per_line[start:end]

            if len(stanza_lines) != 8:
                continue

            words = [w for _, w, _, _ in stanza_lines]

            print(f'  Строфа {stanza_idx+1}: {scheme}')
            for i, w in enumerate(words):
                print(f'    [{i}] {w}')

            # Оценки для ключевых пар в ABABCDDC:
            # 0↔2 (A), 1↔3 (B), 4↔7 (C), 5↔6 (D)
            key_pairs = [(0,2,'A-A'), (1,3,'B-B'), (4,7,'C-C'), (5,6,'D-D')]
            print('  Ключевые пары:')
            for i, j, name in key_pairs:
                if i < len(words) and j < len(words):
                    sc = rhyme_score(words[i], words[j])
                    print(f'    {name}: {words[i]}/{words[j]} = {sc:.2f} '
                          f'{"✓" if sc >= 0.47 else "✗"}')
            print()


# ============================================================
# ТОЧКА ВХОДА
# ============================================================

def main():
    if len(sys.argv) < 2:
        print('Использование:')
        print('  python rhyme_detector.py <папка> [output.xlsx]')
        print('  python rhyme_detector.py --debug-words слово1 слово2')
        print('  python rhyme_detector.py --debug-file file.txt')
        sys.exit(1)

    if sys.argv[1] == '--debug-words':
        if len(sys.argv) < 4:
            print('Укажите два слова')
            sys.exit(1)
        debug_rhyme(sys.argv[2], sys.argv[3])
        sys.exit(0)

    if sys.argv[1] == '--debug-file':
        if len(sys.argv) < 3:
            print('Укажите файл')
            sys.exit(1)
        text = Path(sys.argv[2]).read_text(encoding='utf-8')
        debug_poem(text)
        sys.exit(0)

    input_dir   = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path('rhyme_analysis.xlsx')

    if not input_dir.is_dir():
        print(f'Ошибка: {input_dir} не является папкой')
        sys.exit(1)

    txt_files = sorted(input_dir.glob('*.txt'))
    if not txt_files:
        print(f'Нет txt файлов в {input_dir}')
        sys.exit(1)

    print(f'Файлов найдено: {len(txt_files)}')
    all_results: list[dict] = []

    for i, fp in enumerate(txt_files, 1):
        print(f'[{i}/{len(txt_files)}] {fp.name}', end=' ... ')
        result = process_file(fp)
        all_results.append(result)
        rev = 'проверить' if result.get('needs_review') else 'ок'
        sz  = result.get('stanza_size', '?')
        print(f'{result.get("n_lines","?")} строк, строфа={sz} → {result.get("scheme","?")} [{rev}]')

    write_xlsx(all_results, output_path)

    valid  = [r for r in all_results if 'error' not in r]
    n_auto = sum(1 for r in valid if not r.get('needs_review'))
    n_rev  = sum(1 for r in valid if r.get('needs_review'))
    print(f'\nИтого: {len(valid)}, авто: {n_auto}, проверить: {n_rev}')

        # После обработки всех файлов — печатаем диагностику
    print('\n=== Диагностика низкой уверенности ===')
    low_conf = [r for r in all_results 
                if r.get('needs_review') and 'error' not in r]
            
    # Группируем по причине
    no_structure  = [r for r in low_conf if r.get('no_stanza_structure')]
    wrong_size    = [r for r in low_conf 
                    if r.get('debug', {}).get('scheme_variety', 1) > 2]
    varied_schemes = [r for r in low_conf 
                    if r.get('debug', {}).get('top_scheme_ratio', 1) < 0.6]

    print(f'Нет строфической структуры: {len(no_structure)}')
    print(f'Много разных схем строф:     {len(varied_schemes)}')
    print(f'Топ схем у проблемных файлов:')
    problem_schemes = Counter(
        r.get('scheme','?') for r in low_conf
    )
    for scheme, cnt in problem_schemes.most_common(10):
        print(f'  {scheme}: {cnt}')

    # diagnose_ababcddc_failures(all_results=all_results)

if __name__ == '__main__':
    main()
