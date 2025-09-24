from ExplanationEvaluation.tasks.training import train_graph
from ExplanationEvaluation.tasks.replication import replication
import torch

def main():
    _dataset = 'ba2motifs'
    _folder = 'replication'
    _model = 'gnn'
    _explainer = 'pgexplainer'
    config_path = f"./ExplanationEvaluation/configs/{_folder}/models/{_model}/model_{_model}_{_dataset}.json"

    config = Selector(config_path).args
    _dataset = config.model.dataset
    _gnns = config.model.paper

    explainer_config_path = f"./ExplanationEvaluation/configs/{_folder}/explainers/{_explainer}_{_model}/{_dataset}.json"
    exp_config = Selector(explainer_config_path)
    extension = (_folder == 'extension')

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_graph(_dataset, _gnns, config.model, device=device)
    replication(exp_config.args.explainer, extension, device=device)

    for top_ratio in topk_list:
        train_graph(_dataset, _gnns, config.model, re_train=True, top_ratio=top_ratio, device=device)
        replication(exp_config.args.explainer, extension, device=device)

if __name__ == "__main__":
    main()