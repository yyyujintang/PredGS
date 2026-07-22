import argparse
import os
import numpy as np

from openstl.datasets import dataset_parameters
from openstl.utils import (show_video_gif_multiple, show_video_gif_single, show_video_line,
                           show_taxibj, show_taxibj_error, show_weather_bench, show_weather_bench_error)


def min_max_norm(data):
    _min, _max = np.min(data), np.max(data)
    data = (data - _min) / (_max - _min)
    return data


def parse_args():
    parser = argparse.ArgumentParser(
        description='Visualization of a STL model')

    parser.add_argument('--dataname', '-d', default=None, type=str,
                        help='The name of dataset (default: "mmnist")')
    parser.add_argument('--index', '-i', default=0, type=int, help='The index of a video sequence to show')
    parser.add_argument('--work_dirs', '-w', default=None, type=str,
                        help='Path to the work_dir or the path to a set of work_dirs')
    parser.add_argument('--vis_dirs', '-v', action='store_true', default=False,
                        help='Whether to visualize a set of work_dirs')
    parser.add_argument('--reload_input', action='store_true', default=False,
                        help='Whether to reload the input and true for each method')
    parser.add_argument('--save_dirs', '-s', default='vis_figures', type=str,
                        help='The path to save visualization results')
    parser.add_argument('--vis_channel', '-vc', default=-1, type=int,
                        help='Select a channel to visualize as the heatmap')

    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    assert args.dataname is not None and args.work_dirs is not None, \
        'The name of dataset and the path to work_dirs are required'

    # setup results of the STL methods
    base_dir = args.work_dirs
    assert os.path.isdir(args.work_dirs)
    if args.vis_dirs:
        method_list = os.listdir(args.work_dirs)
    else:
        method_list = [args.work_dirs.split('/')[-1]]
        base_dir = base_dir.split(method_list[0])[0]
    
    # Create the save directory based on the index
    args.save_dirs = os.path.join(args.save_dirs, f'index_{args.index}')
    if not os.path.isdir(args.save_dirs):
        os.makedirs(args.save_dirs, exist_ok=True)

    use_rgb = False if args.dataname in ['mfmnist', 'mmnist', 'kth20', 'kth', 'kth40'] else True
    config = args.__dict__
    config.update(dataset_parameters[args.dataname])
    idx, ncols = args.index, config['aft_seq_length']
    # if not os.path.isdir(args.save_dirs):
    #     os.mkdir(args.save_dirs)
    if args.vis_channel != -1:  # choose a channel
        c_surfix = f"_C{args.vis_channel}"
        assert 0 <= args.vis_channel <= config['in_shape'][1], 'Channel index out of range'
    else:
        c_surfix = ""
        assert args.dataname not in ['taxibj', 'weather_uv10_5_625'], 'Please select a channel'

    # loading results
    predicts_dict, predicts_dict_ori, inputs_dict, trues_dict, erro_dict = dict(), dict(), dict(), dict(), dict()
    empty_keys = list()
    for method in method_list:
        try:
            predicts_dict_ori[method] = np.load(os.path.join(base_dir, method, 'saved/preds.npy'))
            if 'weather' in args.dataname:
                predicts_dict[method] = min_max_norm(predicts_dict_ori[method])
            # elif 'taxibj' in args.dataname:
            #     predicts_dict[method] = min_max_norm(predicts_dict_ori[method])
            else:
                predicts_dict[method] = predicts_dict_ori[method]
        except:
            empty_keys.append(method)
            print('Failed to read the results of', method)
    assert len(predicts_dict.keys()) >= 1, 'The results should not be empty'
    for k in empty_keys:
        method_list.pop(method_list.index(k))

    for method in method_list:
        inputs_ori = np.load(os.path.join(base_dir, method_list[0], 'saved/inputs.npy'))
        trues_ori = np.load(os.path.join(base_dir, method_list[0], 'saved/trues.npy'))
        if 'weather' in args.dataname:
            inputs_min_max = min_max_norm(inputs_ori)
            trues_min_max = min_max_norm(trues_ori)
            inputs = show_weather_bench(inputs_min_max[idx, 0:ncols, ...], src_img=None, cmap='GnBu').transpose(0, 3, 1, 2)
            trues = show_weather_bench(trues_min_max[idx, 0:ncols, ...], src_img=None, cmap='GnBu').transpose(0, 3, 1, 2)
        elif 'taxibj' in args.dataname:
            # inputs_min_max = min_max_norm(inputs_ori)
            # trues_min_max = min_max_norm(trues_ori)
            inputs = show_taxibj(inputs_ori[idx, 0:ncols, ...], cmap='viridis').transpose(0, 3, 1, 2)
            trues = show_taxibj(trues_ori[idx, 0:ncols, ...], cmap='viridis').transpose(0, 3, 1, 2)
        else:
            inputs, trues = inputs_ori[idx], trues_ori[idx]
        # if not args.reload_input:  # load the input and true for each method
        #     break
        # else:
        inputs_dict[method], trues_dict[method] = inputs, trues
        erro_dict[method] = np.abs(trues_ori-predicts_dict[method])
        # print(f"erro_dict Map Mean: {erro_dict[method].mean()}")
        # erro_dict[method] = (erro_dict[method] - np.min(erro_dict[method])) / (np.max(erro_dict[method]) - np.min(erro_dict[method]))  # 归一化
        # print(f"erro_dict Map Mean: {erro_dict[method].mean()}")
        # print(f"Error Map Min: {erro_dict[method].min()}, Max: {erro_dict[method].max()}")
        # print(f"inputs_dict Map Min: {inputs_dict[method].min()}, Max: {inputs_dict[method].max()}")
        # print(f"trues_ori Min: {trues_ori.min()}, Max: {trues_ori.max()}")
        # print(f"predicts_dict Map Min: {predicts_dict[method].min()}, Max: {predicts_dict[method].max()}")

        # erro_dict[method] = min_max_norm(erro_dict[method])
        # if 'weather' in args.dataname:
        # #     # erro_dict[method] = erro_dict[method]
        #     erro_dict[method] = min_max_norm(erro_dict[method])
            # min-max后再abs
            # erro_dict[method] = np.abs(trues_min_max-predicts_dict[method])
            # # abs后再min-max
            # erro_dict[method] = min_max_norm(erro_dict[method])

    # plot gifs and figures of the STL methods
    for i, method in enumerate(method_list):
        # print(method, predicts_dict[method][idx].shape)
        if args.reload_input:
            inputs, trues = inputs_dict[method], trues_dict[method]
        if 'weather' in args.dataname:
            preds = show_weather_bench(predicts_dict[method][idx, 0:ncols, ...],
                                       src_img=None, cmap='GnBu', vis_channel=args.vis_channel)
            preds = preds.transpose(0, 3, 1, 2)
            
            # error = show_weather_bench_error(erro_dict[method][idx, 0:ncols, ...],
            #                            src_img=None, cmap='GnBu', vis_channel=args.vis_channel)
            error = show_weather_bench_error(erro_dict[method][idx, 0:ncols, ...],
                                       cmap='GnBu', vis_channel=args.vis_channel)
            # print(f"error Min: {error.min()}, Max: {error.max()}")
            error = error.transpose(0, 3, 1, 2)
            
            
        elif 'taxibj' in args.dataname:
            preds = show_taxibj(predicts_dict[method][idx, 0:ncols, ...],
                                cmap='viridis', vis_channel=args.vis_channel)
            preds = preds.transpose(0, 3, 1, 2)
            # print(f"preds Min: {preds.min()}, Max: {preds.max()}")
            error = show_taxibj_error(erro_dict[method][idx, 0:ncols, ...],
                                       cmap='viridis', vis_channel=args.vis_channel)
            error = error.transpose(0, 3, 1, 2)
            # print(f"error Min: {error.min()}, Max: {error.max()}")
            print(f"error mean: {error.mean()}")
        else:
            preds = predicts_dict[method][idx]
            error = erro_dict[method][idx]

        if i == 0:
            show_video_line(inputs.copy(), ncols=config['pre_seq_length'], cmap='viridis', vmax=0.6, cbar=False,
                out_path='{}/{}_input{}'.format(args.save_dirs, args.dataname+c_surfix, str(idx)+'.png'),
                format='png', use_rgb=use_rgb)
            show_video_line(trues.copy(), ncols=config['aft_seq_length'], cmap='viridis', vmax=0.6, cbar=False,
                out_path='{}/{}_true{}'.format(args.save_dirs, args.dataname+c_surfix, str(idx)+'.png'),
                format='png', use_rgb=use_rgb)
            # show_video_gif_single(inputs.copy(), use_rgb=use_rgb,
            #     out_path='{}/{}_{}_{}_input'.format(args.save_dirs, args.dataname+c_surfix, method, idx))
            # show_video_gif_single(trues.copy(), use_rgb=use_rgb,
            #     out_path='{}/{}_{}_{}_true'.format(args.save_dirs, args.dataname+c_surfix, method, idx))
        # print(f"Preds Min: {preds.min()}, Max: {preds.max()}")
        show_video_line(preds, ncols=ncols, cmap='viridis', vmax=1.0, cbar=False,
                        out_path='{}/{}_{}_{}'.format(args.save_dirs, args.dataname+c_surfix, method, str(idx)+'.png'),
                        format='png', use_rgb=use_rgb)
        # error_array = erro_dict[method][idx, 0:ncols, ...]
        print(f"Error Min: {error.min()}, Max: {error.max()}")
        show_video_line(error, ncols=ncols, cmap='viridis', vmax=1.0, cbar=False,
                        out_path='{}/{}_{}_{}_error.png'.format(args.save_dirs, args.dataname+c_surfix, method, str(idx)),
                        format='png', use_rgb=use_rgb)
        # show_video_gif_multiple(inputs, trues, preds, use_rgb=use_rgb,
        #                         out_path='{}/{}_{}_{}'.format(args.save_dirs, args.dataname+c_surfix, method, idx))
        # show_video_gif_single(preds, use_rgb=use_rgb,
        #                       out_path='{}/{}_{}_{}_pred'.format(args.save_dirs, args.dataname+c_surfix, method, idx))


if __name__ == '__main__':
    main()