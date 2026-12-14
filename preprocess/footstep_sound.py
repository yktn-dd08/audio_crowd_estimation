import glob
import json
import os.path
import zlib

import librosa
import argparse
import numpy as np
import pandas as pd
import scipy as sp
import matplotlib.pyplot as plt
from scipy.io import wavfile
from common.audio_crowd import EnvSoundConfig, EnvSoundInfo, FootTagSetting
from common.logger import get_logger
from common.decompose import NMFD


WAV_FILE_FOOTSTEP = [
    '1-155858-A-25.wav',
    '1-155858-B-25.wav',
    '1-155858-C-25.wav',
    '1-155858-D-25.wav',
    '1-155858-E-25.wav',
    '1-155858-F-25.wav',
    '1-223162-A-25.wav',
    '1-51147-A-25.wav',
    '2-209471-A-25.wav',
    '2-209472-A-25.wav',
    '2-209473-A-25.wav',
    '2-209474-A-25.wav',
    '2-209475-A-25.wav',
    '2-209476-A-25.wav',
    '2-209477-A-25.wav',
    '2-209478-A-25.wav',
    '3-103597-A-25.wav',
    '3-103598-A-25.wav',
    '3-103599-A-25.wav',
    '3-103599-B-25.wav',
    '3-249913-A-25.wav',
    '3-94342-A-25.wav',
    '3-94343-A-25.wav',
    '3-94344-A-25.wav',
    '4-117627-A-25.wav',
    '4-117630-A-25.wav',
    '4-194979-A-25.wav',
    '4-194981-A-25.wav',
    '4-198962-A-25.wav',
    '4-198962-B-25.wav',
    '4-218304-A-25.wav',
    '4-218304-B-25.wav',
    '5-234263-A-25.wav',
    '5-234855-A-25.wav',
    '5-243025-A-25.wav',
    '5-244310-A-25.wav',
    '5-263490-A-25.wav',
    '5-263491-A-25.wav',
    '5-263501-A-25.wav',
    '5-51149-A-25.wav'
]
FS = 16000
logger = get_logger('preprocess.footstep_sound')

"""
from preprocess.footstep_sound import *
conf = EnvSoundConfig.read_json('./footstep_config.json')
conf.config['1-155858-A-25'].save_segment(org_folder='./data/ambient_sound/audio', res_folder='./data/ambient_sound/footstep/1-155858-A-25')
"""


def footstep_segmentation(config_json, input_folder, output_folder):
    conf = EnvSoundConfig.read_json(config_json)
    for tag, sound_info in conf.config.items():
        if sound_info.flag:
            res_folder = f'{output_folder}/{tag}'
            sound_info.save_segment_corr(org_folder=input_folder, res_folder=res_folder)
            logger.info(f'{tag}: # of segments={len(sound_info.segment) - 1}, saved footstep segments in {res_folder}.')
        else:
            logger.info(f'{tag}: flag={sound_info.flag}, segmentation skipped.')
    return


def plot_spectrogram():
    folder = './data/ambient_sound/audio'
    for wf in WAV_FILE_FOOTSTEP:
        fs, signal = wavfile.read(f'{folder}/{wf}')
        if fs != FS:
            signal = librosa.resample(y=signal.astype(float), orig_sr=fs, target_sr=FS)

        # fig = plt.figure()
        _, _, stft = sp.signal.stft(x=signal, fs=FS, window='hann', nperseg=1024,
                                    noverlap=1024 - 256)
        fig, ax = plt.subplots(1, 1)
        ax.imshow(np.abs(stft)**0.1, cmap='rainbow')
        ax.invert_yaxis()
        plt.xlabel("Time index")
        plt.ylabel("Frequency index")
        output_folder = 'workspace/footstep'
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        plt.savefig(f'{output_folder}/' + wf.replace('.wav', '.png'))
        plt.close()
        plt.cla()

        power_series = np.sum(np.abs(stft), axis=0)
        plt.figure()
        plt.plot(np.log10(power_series))
        plt.savefig(f'{output_folder}/pt_' + wf.replace('.wav', '.png'))
        plt.close()
        plt.cla()
    return


def footstep_decompose(wav_name):
    fs, signal = wavfile.read(wav_name)
    if fs != FS:
        # down-sampling
        signal = librosa.resample(y=signal.astype(float), orig_sr=fs, target_sr=FS)
    _, _, x = sp.signal.stft(x=signal, fs=FS, window='hann', nperseg=1024, noverlap=512)
    abs_x = np.abs(x)
    freq_num = x.shape[0]
    dt = 5
    alpha = 1.0 / (dt / 4)
    kk = 1
    init_w = np.tile(np.array([t * np.exp(-alpha * t) for t in range(dt)])[:, np.newaxis], freq_num).T
    init_w = init_w[:, np.newaxis, :]
    init_w = np.tile(init_w, (1, kk, 1))
    nmfd = NMFD(v=abs_x, k=kk, dt=dt, init_w=init_w, n_iter=100)
    w, h = nmfd.fit()

    for k in range(kk):
        fig = plt.figure(figsize=(10, 8))
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.imshow(np.log(w[:, k, :]), cmap='rainbow')
        ax1.invert_yaxis()
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.plot(h[k, :])
        plt.savefig(f'workspace/nmfd_test{k}.png')
        plt.close()
    return


def file_seed_offset(file_path):
    """ファイル名(拡張子なし)から決まる、実行環境に依らない乱数シードのずらし幅。"""
    name = os.path.splitext(os.path.basename(file_path))[0]
    return zlib.crc32(name.encode('utf-8')) % 1000003


def add_foot_tag(input_csv, output_csv, config_json, foot_tag_json, random_state_offset=0):
    """random_state_offsetを指定すると、foottag設定のrandom_stateにその値を足して使う。"""
    logger.info(f'Read {input_csv}')
    df = pd.read_csv(input_csv)
    id_list = pd.unique(df['id'].astype(str)).tolist()
    logger.info(f'# of ID: {len(id_list)}')

    foot_tag_setting = FootTagSetting.read_json(foot_tag_json)
    if random_state_offset:
        foot_tag_setting.random_state += int(random_state_offset)
        logger.info(f'random_state: {foot_tag_setting.random_state} (offset {random_state_offset})')
    conf = EnvSoundConfig.read_json(config_json)
    foot_tag_list = foot_tag_setting.get_tag_list(conf, len(id_list))
    height_list = foot_tag_setting.get_height_list(len(id_list))
    logger.info(f'Foot Tag List: {list(set(foot_tag_list))}')

    foot_tag_dict = {pid: foot_tag for pid, foot_tag in zip(id_list, foot_tag_list)}
    height_dict = {pid: height for pid, height in zip(id_list, height_list)}
    df['foot_tag'] = df['id'].apply(lambda x: foot_tag_dict[str(x)])
    df['height'] = df['id'].apply(lambda x: height_dict[str(x)] / 100)
    df['foot_step'] = df['height'] * 0.35
    steps = foot_tag_setting.get_foot_step_list(len(id_list))
    if steps is not None:
        step_dict = dict(zip(id_list, steps))
        df['foot_step'] = df['id'].apply(lambda x: step_dict[str(x)])

    logger.info(f'Write {output_csv}')
    folder = os.path.dirname(output_csv)
    os.makedirs(folder, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return


def foot_tag_all(glob_path, folder_before, folder_after, foot_tag_json, config_json='./footstep_config.json',
                 seed_by_file=False):
    """
    seed_by_file=Trueのとき、ファイル名ごとにrandom_stateをずらす(file_seed_offset)。
    既定(False)では全ファイルで同じrandom_stateを使うため、人物IDが同じなら同じタグ・歩幅になる。
    1シーン1人のように人数が少ない場合はTrueにする。ファイル名が同じなら別の出力先でも同じ乱数になる。
    """
    file_list = sorted(glob.glob(glob_path))
    for file_path in file_list:
        file_name = os.path.basename(file_path)
        output_path = file_path.replace(f'/{folder_before}/', f'/{folder_after}/')
        logger.info(f'Add foot tag to {file_name} and save to {output_path}')
        if os.path.exists(output_path):
            logger.info(f'Output file {output_path} already exists. Skipping.')
            continue
        add_foot_tag(
            input_csv=file_path,
            output_csv=output_path,
            config_json=config_json,
            foot_tag_json=foot_tag_json,
            random_state_offset=file_seed_offset(file_path) if seed_by_file else 0
        )
    logger.info(f'{len(file_list)} files are completed.')
    return


def execute_json(json_path):
    with open(json_path, 'r') as f:
        config = json.load(f)
    option = config.get('option', 'foot_tag')
    common_input = config.get('input', None)
    common_output = config.get('output', None)
    common_config_json = config.get('config_json', './footstep_config.json')
    common_foot_tag_json = config.get('foot_tag_json', None)
    if option == 'foot_tag_all':
        # file_list = glob.glob(config['param']['path'])
        glob_path = config['param']['path']
        folder_before = config['param']['folder_before']
        folder_after = config['param']['folder_after']
        foot_tag_all(glob_path, folder_before, folder_after, common_config_json, common_foot_tag_json)
        # for file_path in file_list:
        #     file_name = os.path.basename(file_path)
        #     output_path = file_path.replace(f'/{folder_before}/', f'/{folder_after}/')
        #     logger.info(f'Add foot tag to {file_name} and save to {output_path}')
        #     if os.path.exists(output_path):
        #         logger.info(f'Output file {output_path} already exists. Skipping.')
        #         continue
        #     add_foot_tag(
        #         input_csv=file_path,
        #         output_csv=output_path,
        #         config_json=common_config_json,
        #         foot_tag_json=common_foot_tag_json
        #     )
        # logger.info(f'{len(file_list)} files are completed.')
    else:
        task_list = config['task_list']
        for task_name, task_config in task_list.items():
            logger.info(f'Execute task: {task_name}')
            if option == 'segment':
                footstep_segmentation(
                    config_json=task_config.get('config_json', common_config_json),
                    input_folder=task_config.get('input', common_input),
                    output_folder=task_config.get('output', common_output)
                )
            elif option == 'foot_tag':
                add_foot_tag(
                    input_csv=task_config.get('input', common_input),
                    output_csv=task_config.get('output', common_output),
                    config_json=task_config.get('config_json', common_config_json),
                    foot_tag_json=task_config.get('foot_tag_json', common_foot_tag_json)
                )
        logger.info(f'{len(task_list)} tasks are completed.')
    return


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-opt', '--option', type=str, choices=['segment', 'foot_tag', 'json'],
                        default='segment')
    parser.add_argument('-ic', '--input-config-json', type=str)
    parser.add_argument('-i', '--input', type=str)
    parser.add_argument('-o', '--output', type=str)
    parser.add_argument('-c', '--config-json', type=str, default='./footstep_config.json')
    parser.add_argument('-f', '--foot-tag-json', type=str)
    args = parser.parse_args()
    if args.option == 'json':
        execute_json(args.input_config_json)
    elif args.option == 'segment':
        footstep_segmentation(args.config_json, args.input, args.output)
    elif args.option == 'foot_tag':
        add_foot_tag(args.input, args.output, args.config_json, args.foot_tag_json)
    # TODO implement of footstep decomposition
    # plot_spectrogram()
    # footstep_decompose('./data/ambient_sound/audio/1-155858-A-25.wav')
