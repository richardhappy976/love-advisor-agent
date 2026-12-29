"""OCR 文本提取器

使用 PaddleOCR 从截图中提取文字
优化：关闭方向分类器、按图片内容哈希多级缓存
"""

import logging
import hashlib
import platform
from typing import List, Tuple, Optional
from pathlib import Path
import numpy as np

from ..utils.cache import get_cache
from ..utils.opt_config import get_opt_config

logger = logging.getLogger(__name__)


class OCRExtractor:
    """OCR 文本提取器

    优化特性：
    - 关闭方向分类器（微信截图无旋转文字，省去一次模型前向）
    - PaddleOCR 中文默认即 PP-OCR mobile 轻量检测/识别模型
    - 结果按图片内容哈希写入多级缓存，同一截图重复上传直接命中
    """

    def __init__(self, lang: str = "ch", use_gpu: bool = False):
        """初始化 OCR 引擎

        Args:
            lang: 语言（ch=中文, en=英文）
            use_gpu: 是否使用 GPU（Mac 不支持，设为 False）
        """
        self.lang = lang
        self.use_gpu = use_gpu
        self._ocr = None

        ocr_cfg = get_opt_config().get("ocr", {})
        self.use_angle_cls = ocr_cfg.get("use_angle_cls", False)
        self.cache_ttl = ocr_cfg.get("cache_ttl", 86400)

    def _init_ocr(self):
        """延迟初始化 OCR（避免导入时加载模型）"""
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
                logger.info("初始化 PaddleOCR...")
                self._ocr = PaddleOCR(
                    use_angle_cls=self.use_angle_cls,
                    lang=self.lang,
                    use_gpu=self.use_gpu,
                    # MKL-DNN 仅 x86 CPU 可用，Apple Silicon 上开启无效
                    enable_mkldnn=not self.use_gpu and platform.machine().lower() in ("x86_64", "amd64"),
                    show_log=False
                )
                logger.info(f"PaddleOCR 初始化完成 (angle_cls={self.use_angle_cls})")
            except Exception as e:
                logger.error(f"PaddleOCR 初始化失败: {e}")
                raise

    def extract_text_from_image(
        self,
        image_path: str,
        return_positions: bool = True
    ) -> List[Tuple[str, Optional[Tuple]]]:
        """从图片提取文字

        Args:
            image_path: 图片路径
            return_positions: 是否返回文字位置信息

        Returns:
            List of (text, bbox) tuples
            bbox: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] 四个角的坐标
        """
        image_file = Path(image_path)
        if not image_file.exists():
            raise FileNotFoundError(f"图片不存在: {image_path}")

        # 缓存 key 用图片内容哈希，与文件名/路径无关
        image_hash = hashlib.md5(image_file.read_bytes()).hexdigest()
        cache_key = f"ocr:{image_hash}:{self.lang}:{self.use_angle_cls}:{return_positions}"
        cached = get_cache().get(cache_key)
        if cached is not None:
            logger.info(f"OCR 缓存命中: {image_path}")
            return [tuple(item) for item in cached]

        self._init_ocr()

        logger.info(f"OCR 识别图片: {image_path}")

        try:
            result = self._ocr.ocr(str(image_file), cls=self.use_angle_cls)

            if not result or not result[0]:
                logger.warning("OCR 未识别到任何文字")
                return []

            extracted = []
            for line in result[0]:
                bbox = line[0]  # 位置信息 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                text_info = line[1]  # (text, confidence)
                text = text_info[0]
                confidence = text_info[1]

                if return_positions:
                    extracted.append((text, bbox, confidence))
                else:
                    extracted.append((text, None, confidence))

            logger.info(f"识别到 {len(extracted)} 行文字")
            get_cache().set(cache_key, extracted, ttl=self.cache_ttl)
            return extracted

        except Exception as e:
            logger.error(f"OCR 识别失败: {e}")
            raise


    def extract_text_only(self, image_path: str) -> str:
        """仅提取文字内容（不含位置）

        Args:
            image_path: 图片路径

        Returns:
            提取的文字（换行分隔）
        """
        result = self.extract_text_from_image(image_path, return_positions=False)
        texts = [item[0] for item in result]
        return '\n'.join(texts)

    def extract_with_layout(self, image_path: str) -> List[dict]:
        """提取文字并保留布局信息

        Args:
            image_path: 图片路径

        Returns:
            List of dicts with text, position, confidence
        """
        result = self.extract_text_from_image(image_path, return_positions=True)

        layout_info = []
        for text, bbox, confidence in result:
            if bbox:
                # 计算文字块的中心点和宽高
                x_coords = [p[0] for p in bbox]
                y_coords = [p[1] for p in bbox]

                center_x = sum(x_coords) / 4
                center_y = sum(y_coords) / 4
                width = max(x_coords) - min(x_coords)
                height = max(y_coords) - min(y_coords)

                layout_info.append({
                    'text': text,
                    'bbox': bbox,
                    'center_x': center_x,
                    'center_y': center_y,
                    'width': width,
                    'height': height,
                    'confidence': confidence
                })
            else:
                layout_info.append({
                    'text': text,
                    'confidence': confidence
                })

        return layout_info
