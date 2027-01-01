import torch
from models.pinn_2d import GasPINN
from models.baselines import ConvLSTM_Baseline
from models.extra_baselines import (
    CNOBaseline,
    DeepONetBaseline,
    FNOBaseline,
    LegacyPFSBaseline,
    ResNetBaseline,
    ShallowCNNBaseline,
    UNetBaseline,
)
def build_model(algo: str, in_ch: int, out_ch: int, img_size: int, arch: dict, device: torch.device):
    algo = algo.lower()
    if algo in {"mambano", "mno", "mambano_no_lno", "mno_nolno", "vanilla_mambano", "vanilla"}:
        from MambaNOModule_gas import MambaNO
    if algo in {"mambano", "mno"}:
        return MambaNO(in_size=img_size, embed_dim=arch.get("embed_dim", 32),
                       depths=arch.get("depths", [2,2,2,2]), N_res_neck=arch.get("N_res_neck", 6),
                       obs_val_in_dim=arch.get("obs_val_in_dim", 3),
                       d_state=arch.get("d_state", 16),
                       drop_rate=arch.get("drop_rate", 0.0), attn_drop_rate=arch.get("attn_drop_rate", 0.0),
                       drop_path_rate=arch.get("drop_path_rate", 0.1), use_checkpoint=arch.get("use_checkpoint", False),
                       use_lno=True,
                       use_gcn=arch.get("use_gcn", True),
                       use_scan=arch.get("use_scan", True),
                       use_convgru=arch.get("use_convgru", True),
                       backbone_variant=arch.get("mambano_backbone", "modified")).to(device)
    if algo in {"mambano_no_lno", "mno_nolno"}:
        return MambaNO(in_size=img_size, embed_dim=arch.get("embed_dim", 32),
                       depths=arch.get("depths", [2,2,2,2]), N_res_neck=arch.get("N_res_neck", 6),
                       obs_val_in_dim=arch.get("obs_val_in_dim", 3),
                       d_state=arch.get("d_state", 16),
                       drop_rate=arch.get("drop_rate", 0.0), attn_drop_rate=arch.get("attn_drop_rate", 0.0),
                       drop_path_rate=arch.get("drop_path_rate", 0.1), use_checkpoint=arch.get("use_checkpoint", False),
                       use_lno=False,
                       use_scan=arch.get("use_scan", True),
                       use_convgru=arch.get("use_convgru", True),
                       backbone_variant=arch.get("mambano_backbone", "modified")).to(device)
    if algo in {"vanilla_mambano", "vanilla"}:
        return MambaNO(in_size=img_size, embed_dim=arch.get("embed_dim", 32),
                       depths=arch.get("depths", [1,1,1,1]), N_res_neck=arch.get("N_res_neck", 4),
                       obs_val_in_dim=arch.get("obs_val_in_dim", 3),
                       d_state=arch.get("d_state", 16),
                       drop_rate=arch.get("drop_rate", 0.0), attn_drop_rate=arch.get("attn_drop_rate", 0.0),
                       drop_path_rate=arch.get("drop_path_rate", 0.1), use_checkpoint=arch.get("use_checkpoint", False),
                       use_lno=arch.get("use_lno", True),
                       use_scan=arch.get("use_scan", True),
                       use_convgru=arch.get("use_convgru", True),
                       backbone_variant=arch.get("mambano_backbone", "modified")).to(device)
    if algo in {"lmo"}:
        from models.LMO_Gas import LMOForGas

        return LMOForGas(
            in_channels=in_ch,
            out_channels=out_ch,
            img_size=img_size,
            embed_dim=arch.get("embed_dim", 32),
            depth=arch.get("depth", 8),
            add_src_head=True
        ).to(device)
    if algo in {"recfno"}:
        from models.RecFNO_Gas import RecFNOModel

        return RecFNOModel(in_channels=in_ch, out_channels=out_ch,
                           modes1=arch.get("modes1", 16), modes2=arch.get("modes2", 16),
                           width=arch.get("width", 64)).to(device)
    if algo in {"lstm", "convlstm"}:
        return ConvLSTM_Baseline(
            in_ch=in_ch,
            out_ch=out_ch,
            hidden_dim=arch.get("hidden_dim", arch.get("embed_dim", 64)),
        ).to(device)
    if algo in {"pfs"}:
        return LegacyPFSBaseline(
            in_ch=in_ch,
            out_ch=out_ch,
            hidden_dim=arch.get("embed_dim", 32),
        ).to(device)
    if algo in {"cnn", "shallow_cnn"}:
        return ShallowCNNBaseline(
            in_ch=in_ch,
            out_ch=out_ch,
            hidden_dim=arch.get("embed_dim", 32),
        ).to(device)
    if algo in {"unet", "u-net"}:
        return UNetBaseline(
            in_ch=in_ch,
            out_ch=out_ch,
            base_ch=arch.get("embed_dim", 32),
        ).to(device)
    if algo in {"resnet", "resnet_cnn"}:
        return ResNetBaseline(
            in_ch=in_ch,
            out_ch=out_ch,
            hidden_dim=arch.get("embed_dim", 64),
            depth=arch.get("depth", 8),
        ).to(device)
    if algo in {"fno"}:
        return FNOBaseline(
            in_ch=in_ch,
            out_ch=out_ch,
            width=arch.get("width", arch.get("embed_dim", 64)),
            depth=arch.get("depth", 4),
            modes1=arch.get("modes1", 16),
            modes2=arch.get("modes2", 16),
        ).to(device)
    if algo in {"deeponet", "deepoperator"}:
        return DeepONetBaseline(
            in_ch=in_ch,
            out_ch=out_ch,
            grid_size=img_size,
            latent_dim=arch.get("embed_dim", 128),
            sensor_count=arch.get("max_sensors"),
        ).to(device)
    if algo in {"cno"}:
        return CNOBaseline(
            in_ch=in_ch,
            out_ch=out_ch,
            grid_size=img_size,
            hidden_dim=arch.get("embed_dim", 32),
            depth=arch.get("depth", 2),
        ).to(device)

    if algo == "pinn":
        if GasPINN is None:
            raise ImportError("Could not import GasPINN from models.pinn_2d")
        # 映射参数：
        # embed_dim -> hidden_dim (PINN的隐藏层宽度)
        # depth -> depth (PINN的层数)
        return GasPINN(
            in_ch=in_ch,
            out_ch=out_ch,
            grid_size=img_size,
            hidden_dim=arch.get("embed_dim", 128), # 默认 128
            depth=arch.get("depth", 6)            # 默认 6 层
        ).to(device)

    raise ValueError(f"Unknown algo: {algo}")
