import torch


class AnchorGenerator:
    """鐢熸垚 RPN 浣跨敤鐨?anchors銆?
    姣忎釜鐗瑰緛鍥句綅缃敓鎴?len(sizes) * len(ratios) 涓?anchors銆?    stride 琛ㄧず鐗瑰緛鍥剧浉閭讳綅缃湪鍘熷浘涓婄殑鍍忕礌闂撮殧銆?    """

    def __init__(self, sizes=(128, 256, 512), ratios=(0.5, 1.0, 2.0), stride=16):
        self.sizes = sizes
        self.ratios = ratios
        self.stride = stride

    def generate_base_anchors(self):
        """鐢熸垚涓績鍦?(0, 0) 鐨勫熀纭€ anchors銆?
        return: [A, 4]锛孉=len(sizes)*len(ratios)锛寈yxy 鏍煎紡
        """
        anchors = []

        for size in self.sizes:
            area = size * size

            for ratio in self.ratios:
                width = torch.sqrt(torch.tensor(area / ratio))
                height = width * ratio

                xmin = -0.5 * width
                ymin = -0.5 * height
                xmax = 0.5 * width
                ymax = 0.5 * height

                anchors.append([xmin, ymin, xmax, ymax])

        return torch.tensor(anchors, dtype=torch.float32)

    def generate_shifts(self, feature_height, feature_width):
        """鐢熸垚鐗瑰緛鍥炬瘡涓綅缃槧灏勫埌鍘熷浘鍧愭爣绯荤殑骞崇Щ閲忋€?
        return: [H*W, 4]锛屾瘡琛屾槸 [shift_x, shift_y, shift_x, shift_y]
        """
        shift_x = torch.arange(feature_width, dtype=torch.float32) * self.stride
        shift_y = torch.arange(feature_height, dtype=torch.float32) * self.stride
        shift_y, shift_x = torch.meshgrid(shift_y, shift_x, indexing="ij")

        shift_x = shift_x.reshape(-1)
        shift_y = shift_y.reshape(-1)

        return torch.stack([shift_x, shift_y, shift_x, shift_y], dim=1)

    def generate_anchors(self, feature_height, feature_width):
        """鎶?base anchors 骞崇Щ鍒版暣寮犵壒寰佸浘鐨勬墍鏈変綅缃€?
        return: [H*W*A, 4]
        椤哄簭鏄厛閬嶅巻鐗瑰緛鍥句綅缃紝鍐嶉亶鍘嗚浣嶇疆鐨?A 涓?anchors銆?        """
        base_anchors = self.generate_base_anchors()
        shifts = self.generate_shifts(feature_height, feature_width)

        anchors = shifts[:, None, :] + base_anchors[None, :, :]
        return anchors.reshape(-1, 4)
