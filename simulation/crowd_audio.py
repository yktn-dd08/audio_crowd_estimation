import argparse
import zlib
from functools import lru_cache
from simulation.util import *
logger = get_logger('simulation.crowd_audio')


@lru_cache(maxsize=None)
def _load_background_folder(folder):
    """背景雑音フォルダ内のWAVをSRのfloat配列として読み込む（スケールは変えない）。"""
    files = sorted(glob.glob(f'{folder}/*.wav'))
    if not files:
        raise FileNotFoundError(f'No wav files in background folder: {folder}')
    result = []
    for f in files:
        fs, x = wavfile.read(f)
        if x.dtype == np.int16:
            x = x.astype(float) / 32768.0
        elif x.dtype == np.int32:
            x = x.astype(float) / 2147483648.0
        else:
            x = x.astype(float)
        if x.ndim > 1:
            x = x[:, 0]
        if fs != SR:
            x = librosa.resample(y=x, orig_sr=fs, target_sr=SR)
        result.append((f, x))
    return result


def make_background(n_samples, background_folder, background_weights=None, background_gain_db=None,
                    seed=None, crossfade_sec=0.02):
    """
    背景雑音を n_samples 分作る。
    background_folder(フォルダまたはそのリスト)から background_weights の確率でフォルダを1つ選び、
    その中のWAVをランダムな順番・開始位置でつなげる（つなぎ目はクロスフェード）。
    background_gain_db=[最小, 最大] を指定すると一様分布の音量[dB]を掛ける。
    """
    folders = [background_folder] if isinstance(background_folder, str) else list(background_folder)
    weights = np.ones(len(folders)) if background_weights is None else np.asarray(background_weights, dtype=float)
    rng = np.random.default_rng(seed)
    k = int(rng.choice(len(folders), p=weights / weights.sum()))
    bank = _load_background_folder(folders[k])
    fade = max(1, int(crossfade_sec * SR))
    out = np.zeros(n_samples)
    pos, used = 0, []
    while pos < n_samples:
        f, x = bank[int(rng.integers(len(bank)))]
        if len(x) <= 2 * fade:
            continue
        st = int(rng.integers(0, max(1, len(x) - 2 * fade)))
        piece = x[st:].copy()
        if pos > 0:  # 前の素材とクロスフェード
            n = min(fade, len(piece), pos)
            ramp = np.linspace(0.0, 1.0, n)
            out[pos - n:pos] = out[pos - n:pos] * (1 - ramp) + piece[:n] * ramp
            piece = piece[n:]
        m = min(len(piece), n_samples - pos)
        out[pos:pos + m] = piece[:m]
        used.append({'file': f, 'start_sample': st, 'samples': int(m)})
        pos += m
    gain_db = 0.0 if background_gain_db is None else float(rng.uniform(*background_gain_db))
    out *= 10 ** (gain_db / 20)
    return out, {'folder': folders[k], 'gain_db': gain_db, 'pieces': used}


def audio_crowd_simulation(crowd_csv, room_shp, output_folder, mic_shp=None, snr=None, time_unit=10.0,
                           distance_list=None, grid_shp=None, x_idx_range=None, y_idx_range=None,
                           height=3.0, max_order=0, footstep_folder=None, normalize_footsteps=True,
                           normalize_output=True, n_jobs=-1, output_duration=None, random_seed=None,
                           background_folder=None, background_weights=None, background_gain_db=None):
    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
    signal_info = {}
    if distance_list is None:
        distance_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50]
    signal_info['distance_list'] = distance_list

    crowd_list = Crowd.csv_to_crowd_list(crowd_csv)
    st_time, ed_time = min([c.start_time for c in crowd_list]), max([c.start_time for c in crowd_list])
    signal_info['simulation_time'] = [st_time, ed_time]
    signal_info['crowd_path'] = crowd_csv
    logger.info(f'simulation time: {st_time} - {ed_time}')

    # print('Reading Simulation room shapefile.')
    crowd_sim = CrowdSim.from_shp(room_shp, height, max_order, footstep_folder=footstep_folder,
                                 normalize_footsteps=normalize_footsteps, n_jobs=n_jobs)
    signal_info['shp_file'] = room_shp
    signal_info['corner'] = []
    for i, corner in enumerate(crowd_sim.room_info['corners'].T):
        logger.debug(f'corner {i} - {corner.tolist()}')
        signal_info['corner'].append(corner.tolist())
    logger.info('sampling rate - ' + str(crowd_sim.room_info['fs']))
    logger.info('max_order - ' + str(crowd_sim.room_info['max_order']))
    signal_info['sampling_rate'] = crowd_sim.room_info['fs']
    signal_info['max_order'] = crowd_sim.room_info['max_order']
    crowd_sim.set_crowd(crowd_list)
    room_center = crowd_sim.room_info['corners'].mean(axis=1)

    if mic_shp is None:
        id_list = [0]
        mic_location = np.array([[room_center[0], room_center[1], 0.05]])

    else:
        df = gpd.read_file(mic_shp)
        id_list = [dr['id'] for _, dr in df.iterrows() if crowd_sim.room_polygon.contains(dr['geometry'])]
        mic_location = np.array([[dr['geometry'].x, dr['geometry'].y, dr['height']]
                                 for _, dr in df.iterrows() if crowd_sim.room_polygon.contains(dr['geometry'])])
    crowd_sim.set_microphone(mic_location)
    signal_info['microphone'] = mic_location.tolist()
    for i, mic in enumerate(mic_location.tolist()):
        logger.debug(f'microphone {i} - {mic}')
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    signals = crowd_sim.simulation(multi_process=True, time_unit=time_unit)
    if output_duration is not None:
        samples = int(round(output_duration * SR))
        signals = np.pad(signals[:, :samples], ((0, 0), (0, max(0, samples - signals.shape[1]))))

    # add noise
    max_signal = np.abs(signals).max()

    # 信号値はmaxで割って保存するが、これを残しておかないと複数ケースのシミュレーションを比較できない(スケールがバラバラになる)
    signal_info |= {'signal_max': float(max_signal), 'info': {}}

    if snr is not None:
        sigma_n = crowd_sim.generate_noise_std(snr=snr)
        signals += np.random.normal(0.0, sigma_n, size=signals.shape)
        signal_info['noise_sigma'] = float(sigma_n)

    if background_folder is not None:
        # 背景雑音（実録音・合成雑音など）を加える。乱数はrandom_seedと出力フォルダ名から決め、シーンごとに変える
        bg_seed = [0 if random_seed is None else int(random_seed),
                   zlib.crc32(os.path.basename(os.path.normpath(output_folder)).encode('utf-8'))]
        background, bg_info = make_background(signals.shape[1], background_folder, background_weights,
                                              background_gain_db, seed=bg_seed)
        signals += background[None, :]  # 全マイクに同じ背景雑音を加える
        signal_info['background'] = bg_info | {'weights': background_weights, 'gain_db_range': background_gain_db}

    scale = max_signal if normalize_output and max_signal > 0 else 1.0
    signals = signals / scale
    signal_info.update(normalize_footsteps=normalize_footsteps, normalize_output=normalize_output,
                       output_scale=float(scale), signal_max=float(scale), raw_signal_max=float(max_signal),
                       footstep_folder=footstep_folder, random_seed=random_seed)

    for s in range(len(signals)):
        wav_path = f'{output_folder}/sim_mic{id_list[s]:04}.wav'
        logger.info(f'save wav file - {wav_path}')
        wavfile.write(wav_path, SR, signals[s])
        signal_info['info'][f'ch{s}'] = {'wav_path': wav_path}

    # save crowd with each range
    if grid_shp is None:
        crowd_path = f'{output_folder}/crowd.csv'
        logger.info(f'save crowd csv - {crowd_path}')
        crowd_sim.crowd_density_to_csv(crowd_path)
        signal_info['crowd_path'] = crowd_path
        for s in range(len(signals)):
            each_crowd = f'{output_folder}/crowd_mic{id_list[s]:04}.csv'
            logger.info(f'save crowd from mic{id_list[s]} - {each_crowd}')
            crowd_sim.crowd_density_from_each_mic(mic_index=id_list[s], csv_name=each_crowd,
                                                  distance_list=distance_list)
            signal_info['info'][f'ch{s}'] |= {'each_crowd': each_crowd}
    else:
        crowd_path = f'{output_folder}/crowd_grid.csv'
        crowd_sim.crowd_dendity_from_grid_shp(grid_shp=grid_shp, csv_name=crowd_path,
                                              x_idx_range=x_idx_range, y_idx_range=y_idx_range)
        signal_info['crowd_path'] = crowd_path

    # save footstep info
    crowd_sim.save_footstep_json(f'{output_folder}/footstep_info.json')
    signal_info['footstep_info'] = f'{output_folder}/footstep_info.json'

    with open(f'{output_folder}/signal_info.json', 'w') as f:
        json.dump(signal_info, f, indent=4)
    return


def footstep_simulation_task(config_path):
    with open(config_path, 'r') as f:
        cfg = json.load(f)
    task_list = cfg['task_list']
    overwrite = cfg.get('overwrite', False)
    # Get common parameters
    common_roi_shp = cfg.get('roi_shp', None)
    common_mic_shp = cfg.get('mic_shp', None)
    common_grid_shp = cfg.get('grid_shp', None)
    common_snr = cfg.get('snr', None)
    common_distance_list = cfg.get('distance_list', None)
    common_x_idx_range = cfg.get('x_idx_range', None)
    common_y_idx_range = cfg.get('y_idx_range', None)
    common_height = cfg.get('height', 3.0)
    common_max_order = cfg.get('max_order', 0)

    task_num = 0
    for task_name, task_cfg in task_list.items():
        logger.info(f'[task name]: {task_name}')

        signal_info_path = os.path.join(task_cfg['output_folder'], 'signal_info.json')
        if os.path.exists(signal_info_path) and not overwrite:
            logger.info(f"Output file {signal_info_path} already exists. Skipping task.")
            continue
        audio_crowd_simulation(
            crowd_csv=task_cfg['crowd_csv'],
            output_folder=task_cfg['output_folder'],
            mic_shp=task_cfg.get('params', {}).get('mic_shp', common_mic_shp),
            room_shp=task_cfg.get('params', {}).get('roi_shp', common_roi_shp),
            grid_shp=task_cfg.get('params', {}).get('grid_shp', common_grid_shp),
            snr=task_cfg.get('params', {}).get('snr', common_snr),
            distance_list=task_cfg.get('params', {}).get('distance_list', common_distance_list),
            time_unit=task_cfg.get('params', {}).get('time_unit', 10.0),
            x_idx_range=task_cfg.get('params', {}).get('x_idx_range', common_x_idx_range),
            y_idx_range=task_cfg.get('params', {}).get('y_idx_range', common_y_idx_range),
            height=task_cfg.get('params', {}).get('height', common_height),
            max_order=task_cfg.get('params', {}).get('max_order', common_max_order),
            **{key: task_cfg.get('params', {}).get(key, cfg.get(key, default)) for key, default in
               [('footstep_folder', None), ('normalize_footsteps', True), ('normalize_output', True),
                ('n_jobs', -1), ('output_duration', None), ('random_seed', None),
                ('background_folder', None), ('background_weights', None), ('background_gain_db', None)]}
        )
        task_num += 1
    logger.info(f'{task_num} tasks are completed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', '--option', type=str, required=True,
                        choices=['footstep'], help='simulation option')
    parser.add_argument('-i', '--input-config', type=str, required=True,
                        help='input simulation config file (JSON)')
    args = parser.parse_args()
    if args.option == 'footstep':
        footstep_simulation_task(args.input_config)
