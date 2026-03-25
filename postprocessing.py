import pandas as pd
import re
import sys


# Stanza size to name mapping
STANZA_SIZE_MAP = {
    2: 'двустишие',
    3: 'трёхстишие',
    4: 'катрен',
    5: 'пятистишие',
    6: 'шестистишие',
    7: 'семистишие',
    8: 'восьмистишие',
    9: 'девятистишие',
    10: 'десятистишие',
    11: 'одиннадцатистишие',
    12: 'двенадцатистишие',
}


def get_stanza_name(stanza_size, rhyme_type):
    """
    Determine stanza name based on size and rhyme type.
    Special case: if rhyme type is octava and size is 8, return 'октава'
    """
    if pd.isna(stanza_size):
        return None

    try:
        size = int(stanza_size)
    except (ValueError, TypeError):
        return None

    if size == 8 and pd.notna(rhyme_type):
        if 'октава' in str(rhyme_type).lower():
            return 'октава'

    if size in STANZA_SIZE_MAP:
        return STANZA_SIZE_MAP[size]
    elif size > 12:
        return f'{size}-стишие'
    else:
        return None


def get_rhyme_info(rhyme_type, rhyme_scheme):
    """
    Determine final rhyme value:
    - If rhyme_type contains 'нестандартная', use rhyme_scheme value
    - Otherwise return rhyme_type as-is
    - If both are missing, return None
    """
    rhyme_type_str = str(rhyme_type).strip() if pd.notna(rhyme_type) else ''
    rhyme_scheme_str = str(rhyme_scheme).strip() if pd.notna(rhyme_scheme) else ''

    if not rhyme_type_str or rhyme_type_str == 'nan':
        if rhyme_scheme_str and rhyme_scheme_str != 'nan':
            return rhyme_scheme_str
        return None

    # Check if non-standard - use scheme instead
    if 'нестандартная' in rhyme_type_str.lower():
        if rhyme_scheme_str and rhyme_scheme_str != 'nan':
            return rhyme_scheme_str
        else:
            return 'нестандартная'

    return rhyme_type_str


def parse_meter(meter_str):
    """Parse meter string and return standardized format"""
    if pd.isna(meter_str) or meter_str == '':
        return None

    meter_str = str(meter_str).strip()

    METER_MAP = {
        r'[Яя]мб|^Я(?=\d|\s)': 'Iamb',
        r'[Хх]орей|^Х(?=\d|\s)': 'Trochee',
        r'[Дд]актиль|^Д(?=\d|\s)': 'Dactyl',
        r'[Аа]мфибрахий|^АМ(?=\d|\s)|^Ам(?=\d|\s)': 'Amphibrach',
        r'[Аа]напест|^Ан(?=\d|\s)': 'Anapest',
    }

    def get_meter_name(s):
        for pattern, name in METER_MAP.items():
            if re.search(pattern, s):
                return name
        return None

    if re.search(r'проза', meter_str, re.IGNORECASE):
        return 'Prose'

    def parse_chunk(chunk):
        """
        Parse a single chunk that may contain + for mixed feet of same meter.
        e.g. 'ямб 4+3-стопный' -> ('Iamb', [4, 3], is_plus=True)
             'Я6+Я4'           -> ('Iamb', [6, 4], is_plus=True)
             'Я6'              -> ('Iamb', [6],     is_plus=False)
        Returns (meter_name, feet_list, is_plus_joined)
        """
        chunk = chunk.strip()

        # Split by + to check sub-parts
        plus_parts = re.split(r'\s*\+\s*', chunk)

        if len(plus_parts) == 1:
            # No + at all - simple case
            meter = get_meter_name(chunk)
            feet = [int(f) for f in re.findall(r'\d+', chunk)]
            return meter, feet, False

        # Multiple + parts - check if same meter throughout
        meters_found = [get_meter_name(p) for p in plus_parts]
        meters_found = [m for m in meters_found if m is not None]

        if not meters_found:
            return None, [], False

        # Check if all identified meters are the same
        if len(set(meters_found)) == 1:
            meter_name = meters_found[0]
            # Collect all feet numbers across all + parts
            all_feet = [int(f) for p in plus_parts for f in re.findall(r'\d+', p)]
            return meter_name, all_feet, True
        else:
            # Different meters joined by + -> will be handled as Other_?
            return None, [], False

    # First split by comma, semicolon, 'и' - these always mean _v or Other_?
    top_parts = re.split(r'[,;]\s*|\s+и\s+', meter_str)
    top_parts = [p.strip() for p in top_parts if p.strip()]

    parsed = []  # list of (meter_name, feet_list, is_plus_joined)
    has_cross_meter_plus = False

    for part in top_parts:
        # Check if + joins different meters in this part
        plus_parts = re.split(r'\s*\+\s*', part)
        if len(plus_parts) > 1:
            meters_in_plus = [get_meter_name(p) for p in plus_parts]
            meters_in_plus_clean = [m for m in meters_in_plus if m is not None]
            if len(set(meters_in_plus_clean)) > 1:
                # Different meters joined by + -> Other_?
                has_cross_meter_plus = True
                continue

        meter, feet, is_plus = parse_chunk(part)
        if meter:
            parsed.append((meter, feet, is_plus))

    if not parsed:
        return 'Other_?'

    if has_cross_meter_plus and not parsed:
        return 'Other_?'

    all_meters = [p[0] for p in parsed]

    # If mixed meters across top-level parts -> Other_?
    if len(set(all_meters)) > 1:
        return 'Other_?'

    # If cross-meter + exists alongside same-meter parts -> Other_?
    if has_cross_meter_plus:
        return 'Other_?'

    meter_name = all_meters[0]

    # Single chunk with + feet -> разностопный, e.g. Iamb_43
    if len(parsed) == 1 and parsed[0][2]:  # is_plus_joined
        feet = parsed[0][1]
        if feet:
            return f'{meter_name}_{"".join(str(f) for f in feet)}'
        else:
            return f'{meter_name}_v'

    # Multiple top-level parts (comma/semicolon separated) -> _v
    if len(parsed) > 1:
        all_feet = [f for _, feet, _ in parsed for f in feet]
        if not all_feet:
            return f'{meter_name}_v'
        # All same feet across parts
        if len(set(all_feet)) == 1:
            return f'{meter_name}_{all_feet[0]}'
        return f'{meter_name}_v'

    # Single simple chunk
    meter, feet, _ = parsed[0]
    if not feet:
        return f'{meter_name}_v'
    if len(set(feet)) == 1:
        return f'{meter_name}_{feet[0]}'
    return f'{meter_name}_v'



def process_files(tsv_path, xlsx_path, output_path):
    """Main processing function"""

    print(f"Reading TSV file: {tsv_path}")
    df_poems = pd.read_csv(tsv_path, sep='\t', dtype={'id': str})

    print(f"Reading XLSX file: {xlsx_path}")
    df_verse = pd.read_excel(xlsx_path)

    print(f"Poems TSV shape: {df_poems.shape}")
    print(f"Verse XLSX shape: {df_verse.shape}")
    print(f"\nVerse columns: {df_verse.columns.tolist()}")

    # Extract ID from filename
    df_verse['id'] = df_verse['file'].apply(
        lambda x: str(x).split('_')[0] if pd.notna(x) else None
    )

    # Parse meter
    df_verse['meter_parsed'] = df_verse['result'].apply(parse_meter)

    # Check for required columns
    rhyme_type_col = 'Тип рифмовки'
    rhyme_scheme_col = 'Схема строфы'
    stanza_size_col = 'Размер строфы'

    has_rhyme_type = rhyme_type_col in df_verse.columns
    has_rhyme_scheme = rhyme_scheme_col in df_verse.columns
    has_stanza_size = stanza_size_col in df_verse.columns

    if not has_rhyme_type:
        print(f"WARNING: Column '{rhyme_type_col}' not found in xlsx!")
    if not has_rhyme_scheme:
        print(f"WARNING: Column '{rhyme_scheme_col}' not found in xlsx!")
    if not has_stanza_size:
        print(f"WARNING: Column '{stanza_size_col}' not found in xlsx!")

    # Compute rhyme info
    if has_rhyme_type and has_rhyme_scheme:
        df_verse['rhyme_info'] = df_verse.apply(
            lambda row: get_rhyme_info(row[rhyme_type_col], row[rhyme_scheme_col]),
            axis=1
        )
    elif has_rhyme_type:
        df_verse['rhyme_info'] = df_verse.apply(
            lambda row: get_rhyme_info(row[rhyme_type_col], None),
            axis=1
        )
    elif has_rhyme_scheme:
        df_verse['rhyme_info'] = df_verse[rhyme_scheme_col]
    else:
        df_verse['rhyme_info'] = None

    # Compute stanza name
    if has_stanza_size and has_rhyme_type:
        df_verse['stanza'] = df_verse.apply(
            lambda row: get_stanza_name(row[stanza_size_col], row[rhyme_type_col]),
            axis=1
        )
    elif has_stanza_size:
        df_verse['stanza'] = df_verse[stanza_size_col].apply(
            lambda x: get_stanza_name(x, None)
        )
    else:
        df_verse['stanza'] = None

    # Build clean verse dataframe
    df_verse_clean = df_verse[['id', 'meter_parsed', 'rhyme_info', 'stanza']].copy()
    df_verse_clean = df_verse_clean.rename(columns={'meter_parsed': 'meter'})

    # Merge
    print(f"\nMerging on 'id' column...")
    df_merged = df_poems.merge(df_verse_clean, on='id', how='left')

    print(f"Merged shape: {df_merged.shape}")
    print(f"Rows with meter info: {df_merged['meter'].notna().sum()}")
    print(f"Rows with rhyme info: {df_merged['rhyme_info'].notna().sum()}")
    print(f"Rows with stanza info: {df_merged['stanza'].notna().sum()}")

    print(f"\nSaving to: {output_path}")
    df_merged.to_csv(output_path, sep='\t', index=False)

    return df_merged


def test_stanza_parser():
    test_cases = [
        (2, 'перекрёстная'),
        (4, 'нестандартная'),
        (6, 'шекспировская (6 строк)'),
        (8, 'октава'),
        (8, 'перекрёстная'),
        (14, 'онегинская (вариант)'),
        (None, 'парная'),
    ]

    print("Testing stanza parser:")
    print("-" * 60)
    for size, rhyme_type in test_cases:
        result = get_stanza_name(size, rhyme_type)
        print(f"  size={size}, rhyme_type='{rhyme_type}' -> '{result}'")


def test_rhyme_parser():
    test_cases = [
        ('перекрёстная', 'ABAB'),
        ('перекрёстная; опоясывающая', 'ABABCDDC'),
        ('нестандартная', 'AABCCB'),
        ('нестандартная', ''),
        ('нестандартная', None),
        ('парная', 'AABB'),
        ('белый стих', ''),
        ('онегинская (вариант)', ''),
        ('смешанная', ''),
        ('кольцевая', 'ABBA'),
        ('монорим', 'AAAA'),
        ('октава', 'ABABABCC'),
        (None, 'ABAB'),
        (None, None),
    ]

    print("Testing rhyme parser:")
    print("-" * 60)
    for rhyme_type, scheme in test_cases:
        result = get_rhyme_info(rhyme_type, scheme)
        print(f"  type='{rhyme_type}', scheme='{scheme}' -> '{result}'")


def test_meter_parser():
    test_cases = [
        'ямб 6-стопный',
        'ямб 4+3-стопный',
        'Я6 и Я4',
        'проза',
        'Я6, Я4 и Я5',
        'ямб 4-стопный + в конце Ам4',
        'Я4, Я3, Я5',
        'Я5; Я4, Я3',
        'амфибрахий 4-стопный',
        'АМ4 + АМ3',
        'Я4, Я6',
        '',
        None,
    ]

    print("Testing meter parser:")
    print("-" * 60)
    for test in test_cases:
        result = parse_meter(test)
        print(f"  '{test}' -> '{result}'")


if __name__ == '__main__':
    test_meter_parser()
    print()
    test_rhyme_parser()
    print()
    test_stanza_parser()
    print("\n" + "=" * 60 + "\n")

    if len(sys.argv) == 4:
        tsv_file = sys.argv[1]
        xlsx_file = sys.argv[2]
        output_file = sys.argv[3]
    else:
        tsv_file = 'byron_metadata.tsv'
        xlsx_file = 'joined.xlsx'
        output_file = 'byron_metadata_enriched.tsv'

    df_result = process_files(tsv_file, xlsx_file, output_file)

    print("\nSample of merged data:")
    print(df_result[['id', 'title_eng', 'meter', 'rhyme_info', 'stanza']].head(10).to_string())
