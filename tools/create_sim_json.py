import glob
import json
import argparse
import itertools
import os.path
from datetime import datetime, timedelta


def extract_param_from_codex(codex_dict, v, p, scenario_num=12):
    """
    codexの探索結果から、指定したvとpに対応するパラメータを抽出する。
    Parameters
    ----------
    codex_dict: dict
        codexの探索結果JSONを読み込んだ辞書
    v: float
        速度
    p: int
        人数
    scenario_num: int
        1つのv, pの組み合わせに関して生成するシナリオ数, デフォルトは12

    Returns
    -------
    list[dict]
        抽出されたパラメータのリスト, 各要素は{'c_obs': float, 'r_obs': float, 'c_wall': float, 'r_wall': float}の形式
    """
    search_result = codex_dict['results']
    assert isinstance(search_result, list), "codex_dict['results'] should be a list"
    ext_sr = {}
    for sr in search_result:
        if sr['target_mean_speed'] == v and sr['person_num'] == p:
            ext_sr = sr
            break
    if ext_sr == {}:
        raise ValueError(f"No matching scenario found for v={v} and p={p}")
    result_list = []
    search_num = len(ext_sr['parameter_sets'])
    if search_num == 0:
        raise ValueError(f"No parameter sets found for v={v} and p={p}")
    for sn in range(scenario_num):
        idx = sn % search_num
        each_res = {
            'c_obs': ext_sr['parameter_sets'][idx]['c_obs'],
            'r_obs': ext_sr['parameter_sets'][idx]['r_obs'],
        }
        if 'c_wall' in ext_sr['parameter_sets'][idx] and 'r_wall' in ext_sr['parameter_sets'][idx]:
            each_res['c_wall'] = ext_sr['parameter_sets'][idx]['c_wall']
            each_res['r_wall'] = ext_sr['parameter_sets'][idx]['r_wall']
        result_list.append(each_res)
    return result_list


def sfm_trj_json(codex_json, setting_param, output_json, v_list, p_list, scenario_num=12):
    """
    codexの探索結果をもとに、v_list, p_listの組み合わせで、SFM人流Sim用のJSONを生成する。
    Parameters
    ----------
    codex_json: str
        必須, codexの探索結果JSONファイルパス
    setting_param: dict
        基本パラメータで下記を格納
        roi_shp: str, 必須, ROIのシェープファイルパス
        wall_shp: str, 任意, 壁のシェープファイルパス
        output_folder: str, 必須, 出力フォルダパス
        tag: str, 任意, 人流シミュレーションのタグ(ex: atc_sfm, gc_sfm, rec_sfm)
    output_json: str
        必須, 出力JSONファイルパス
    v_list: list[float]
        必須, 速度のリスト
    p_list: list[int]
        必須, 人数のリスト
    scenario_num: int
        任意, 1つのv, pの組み合わせに関して生成するシナリオ数, デフォルトは12

    Returns
    -------

    """
    with open(codex_json, 'r') as f:
        codex_dict = json.load(f)

    result_dict = {
        'option': 'social_force',
        'param': {
            'simulation_time': 3600,
            'roi_shp': setting_param['roi_shp'],
            'wall_shp': setting_param.get('wall_shp', None),
            'goal_flag': True,
            'dt': 1.0
        }
    }
    base_tag = setting_param['tag']
    for v, p in itertools.product(v_list, p_list):
        scn_param = extract_param_from_codex(codex_dict, v, p, scenario_num)
        vv = f'{int(v * 10):02d}'
        tag_name = f'{base_tag}_v{vv}_p{p}'
        idx = 1
        for param in scn_param:
            task_name = f'{tag_name}_crowd0101_{idx:02d}'
            task_value = {
                'output_csv': f"{setting_param['output_folder']}/roi1_{task_name}.csv",
                'c_obs': param['c_obs'],
                'r_obs': param['r_obs'],
                'desired_speed': v,
                'person_num': p,
                'start_time': f'2024-01-01 {idx:02d}:00:00'
            }
            if 'c_wall' in param.keys() and 'r_wall' in param.keys():
                task_value['c_wall'] = param['c_wall']
                task_value['r_wall'] = param['r_wall']
            result_dict.setdefault('task_list', {})[task_name] = task_value
            idx += 1
    folder = os.path.dirname(output_json)
    os.makedirs(folder, exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(result_dict, f, indent=4)
    return


def rnd_trj_json(setting_param, v_list, p_list, output_json):
    """
    各v_list, p_listの組み合わせで、ランダム人流Sim用のJSONを生成する。
    vとpの組み合わせは、v_listとp_listの全組み合わせで生成される。
    一つのv, pの組み合わせに関して12種類のシナリオを生成する。
    Parameters
    ----------
    output_json: str
        必須, 出力JSONファイルパス
    setting_param: dict
        基本パラメータで下記を格納
        roi_shp: str, 必須, ROIのシェープファイルパス
        wall_shp: str, 任意, 壁のシェープファイルパス
        output_folder: str, 必須, 出力フォルダパス
        tag: str, 任意, 人流シミュレーションのタグ(ex: atc_rnd, gc_rnd, rec_rnd)
        以下は任意（省略時は従来どおり）
        start_time, end_time: float, シミュレーション時間範囲[s]（既定 0, 3600）
        time_step: float, 軌跡の時間刻み[s]（既定 なし=実行側の既定1.0）
        dir_division_list: list[int], 進行方向の分割数のリスト（既定 [8, 4, 2]）
        v_sigma_list: list[float], 速度の標準偏差のリスト（既定 [0.3, 0.2, 0.1, 0.0]）
        person_speed_sigma: float, 人物ごとの平均速度のばらつき（既定 なし=実行側の既定0.1）
        random_seed: int, 指定するとタスクごとに random_seed + 通し番号 を設定（再現性確保）
        file_prefix: str, 出力CSV名の接頭辞（既定 'roi1'）
        repeat_num: int, 各(v, p, dir_division, v_sigma)の組み合わせを繰り返す回数（既定 1）。
            random_seedと併用すると、同じ条件で乱数だけ異なるシーンを複数作れる
    v_list: list[float]
        必須, 速度のリスト
    p_list: list[int]
        必須, 人数のリスト

    Returns
    -------

    """
    result_dict = {
        'option': 'random',
        'param': {
            'start_time': setting_param.get('start_time', 0),
            'end_time': setting_param.get('end_time', 3600),
            'dt': 1.0,
            'roi_shp': setting_param['roi_shp']
        }
    }
    if 'wall_shp' in setting_param:
        result_dict['param']['wall_shp'] = setting_param['wall_shp']
    for key in ['time_step', 'person_speed_sigma']:
        if key in setting_param:
            result_dict['param'][key] = setting_param[key]
    base_tag = setting_param['tag']
    dir_division = setting_param.get('dir_division_list', [8, 4, 2])
    v_sigma = setting_param.get('v_sigma_list', [0.3, 0.2, 0.1, 0.0])
    random_seed = setting_param.get('random_seed', None)
    file_prefix = setting_param.get('file_prefix', 'roi1')
    repeat_num = int(setting_param.get('repeat_num', 1))
    idx_digits = max(2, len(str(len(dir_division) * len(v_sigma) * repeat_num)))
    task_list = {}
    seed_idx = 0
    for v, p in itertools.product(v_list, p_list):
        vv = f'{int(v * 10):02d}'
        tag_name = f'{base_tag}_v{vv}_p{p}'
        idx = 1
        for dd, vs, _ in itertools.product(dir_division, v_sigma, range(repeat_num)):
            task_name = f'{tag_name}_crowd0101_{idx:0{idx_digits}d}'
            task_value = {
                'output_csv': f"{setting_param['output_folder']}/{file_prefix}_{task_name}.csv",
                'dir_division': dd,
                'v': v,
                'v_sigma': vs,
                'person_num': p,
                'datetime_str': (datetime(2024, 1, 1) + timedelta(hours=idx)).strftime('%Y-%m-%d %H:%M:%S')
            }
            if random_seed is not None:
                task_value['random_seed'] = int(random_seed) + seed_idx
            task_list[task_name] = task_value
            idx += 1
            seed_idx += 1
    result_dict['task_list'] = task_list
    folder = os.path.dirname(output_json)
    os.makedirs(folder, exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(result_dict, f, indent=4)
    return


def audio_json(setting_param, output_json):
    """
    設定フォルダ内のすべての人流データに関して、音響シミュレーション用のJSONを生成する。
    Parameters
    ----------
    setting_param: dict
        基本パラメータで下記を格納
        glob_path: str, 必須, 人流CSVのglobパス
        roi_shp: str, 必須, ROIのシェープファイルパス
        mic_shp: str, 必須, マイクのシェープファイルパス
        snr: float, 任意, SNRの値
        height: float, 任意, 人の高さ(m)
        max_order: int, 任意, 音響シミュレーションの最大反射次数
        output_folder: str, 必須, 音響信号の出力フォルダパス
        以下は任意（指定した場合のみJSONに書き出し、crowd_audio.footstep_simulation_taskが読む）
        footstep_folder, normalize_footsteps, normalize_output, n_jobs, output_duration,
        random_seed, distance_list, overwrite, background_folder, background_weights, background_gain_db
    output_json: str
        必須, 出力JSONファイルパス

    Returns
    -------

    """
    glob_path = setting_param['glob_path']
    roi_shp = setting_param['roi_shp']
    mic_shp = setting_param['mic_shp']
    snr = setting_param.get('snr', None)
    height = setting_param.get('height', 3.0)
    max_order = setting_param.get('max_order', 0)
    output_folder = setting_param['output_folder']
    task_list = {}
    for file_path in sorted(glob.glob(glob_path)):
        base_name = os.path.basename(file_path).split('.')[0]
        output_path = f'{output_folder}/{base_name}'
        task_list[base_name] = {
            'crowd_csv': file_path,
            'output_folder': output_path,
            'params': {}
        }
    result_dict = {
        'roi_shp': roi_shp,
        'mic_shp': mic_shp,
        'snr': snr,
        'height': height,
        'max_order': max_order,
    }
    for key in ['footstep_folder', 'normalize_footsteps', 'normalize_output', 'n_jobs', 'output_duration',
                'random_seed', 'distance_list', 'overwrite',
                'background_folder', 'background_weights', 'background_gain_db']:
        if key in setting_param:
            result_dict[key] = setting_param[key]
    result_dict['task_list'] = task_list
    folder = os.path.dirname(output_json)
    os.makedirs(folder, exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(result_dict, f, indent=4)
    return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', '--option', type=str, choices=['sfm_trj', 'rnd_trj', 'audio'], required=True)
    parser.add_argument('-c', '--codex-json', type=str, help='Input codex JSON file path')
    parser.add_argument('-o', '--output-json', type=str, required=True, help='Output JSON file path')
    parser.add_argument('-v', '--v-list', type=float, nargs='+', required=True, help='List of speeds')
    parser.add_argument('-p', '--p-list', type=int, nargs='+', required=True, help='List of person numbers')
    parser.add_argument('-s', '--setting-json', type=str, help='Setting JSON file path for rnd_json option')
    args = parser.parse_args()
    if args.option == 'sfm_trj':
        if not args.codex_json:
            raise ValueError("codex-json is required for codex2json option")
        sfm_trj_json(args.codex_json, args.output_json, args.v_list, args.p_list)
    elif args.option == 'rnd_trj':
        if not args.setting_json:
            raise ValueError("setting-json is required for rnd_json option")
        with open(args.setting_json, 'r') as f:
            setting_param = json.load(f)
        rnd_trj_json(setting_param, args.v_list, args.p_list, args.output_json)
    elif args.option == 'audio':
        if not args.setting_json:
            raise ValueError("setting-json is required for audio option")
        with open(args.setting_json, 'r') as f:
            setting_param = json.load(f)
        audio_json(setting_param, args.output_json)
    return


if __name__ == '__main__':
    main()
