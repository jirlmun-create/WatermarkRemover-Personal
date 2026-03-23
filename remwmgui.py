import os
import sys

# 현재 디렉터리를 파이썬 경로에 추가
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import json
import base64
import tempfile
import threading
from pathlib import Path
from io import BytesIO
from loguru import logger
import webview
# Heavy imports moved inside methods to speed up initial window creation
# import torch
# import cv2
# import numpy as np
# from PIL import Image, ImageDraw
# from remwm import ...
# from transformers import ...


class WatermarkRemoverGUI:
    def __init__(self):
        self.window = None
        self.model_manager = None
        self.florence_model = None
        self.florence_processor = None
        # Lazy check for device
        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        except:
            self.device = "cpu"
        self._is_loading = False

        
    def set_window(self, window):
        self.window = window

    def get_ui_config(self):
        ui_config_path = Path(__file__).parent / "ui" / "config.json"
        try:
            with open(ui_config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load ui config: {e}")
            return {}

    def _call_js(self, fn_name, *args):
        if self.window:
            args_json = [json.dumps(arg) for arg in args]
            js = f"window.{fn_name}({', '.join(args_json)})"
            self.window.evaluate_js(js)

    def browse_file(self):
        file_types = ('Image and Video files (*.jpg;*.jpeg;*.png;*.mp4;*.avi;*.mov;*.mkv)', 'All files (*.*)')
        result = self.window.create_file_dialog(webview.OPEN_DIALOG, allow_multiple=False, file_types=file_types)
        return result[0] if result else None

    def browse_folder(self):
        result = self.window.create_file_dialog(webview.FOLDER_DIALOG)
        return result[0] if result else None

    def load_models(self):
        if self._is_loading:
            return "Already loading"
        
        # 이미 로드된 경우 바로 성공 반환
        if self.florence_model is not None and self.model_manager is not None:
            return True
        
        self._is_loading = True
        try:
            import torch
            from transformers import AutoProcessor, Florence2ForConditionalGeneration
            from remwm import ModelManager, load_lama_model

            self.device = "cuda" if torch.cuda.is_available() else "cpu"

            self._call_js('updateLog', f"모델 로딩 중... (장치: {self.device}) 🚀")
            
            # Florence-2 로드
            self._call_js('updateLog', "Florence-2 모델 로딩 중...")
            torch_dtype = torch.float32
            if self.device == "cuda":
                torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self.florence_model = Florence2ForConditionalGeneration.from_pretrained(
                "florence-community/Florence-2-large",
                torch_dtype=torch_dtype
            ).to(self.device).eval()
            self.florence_processor = AutoProcessor.from_pretrained("florence-community/Florence-2-large")
            
            # LaMA 로드
            self._call_js('updateLog', "LaMA 인페인팅 모델 로딩 중...")
            self.model_manager = load_lama_model(self.device)
            
            self._call_js('updateLog', "모델 로딩 완료! ✨")
            self._is_loading = False
            return True
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
            self._call_js('updateLog', f"모델 로딩 실패: {str(e)} ❌")
            self._is_loading = False
            return str(e)

    def start_processing(self, settings_json):
        try:
            # pywebview는 JS 객체를 Python dict로 자동 변환하거나 JSON 문자열로 전달
            if isinstance(settings_json, str):
                settings = json.loads(settings_json)
            elif isinstance(settings_json, dict):
                settings = settings_json
            else:
                return "Invalid settings format"
            # 백그라운드 스레드에서 실행
            thread = threading.Thread(target=self._run_process, args=(settings,))
            thread.daemon = True
            thread.start()
            return True
        except Exception as e:
            logger.error(f"start_processing error: {e}")
            return str(e)

    def _run_process(self, settings):
        from remwm import handle_one, is_video_file
        import torch
        
        mode = settings.get('mode', 'single')

        
        # input 키 매핑 (index.html은 'input' 키를 사용)
        input_val = settings.get('input', settings.get('input_files', ''))
        
        if isinstance(input_val, list):
            input_files = input_val
        elif input_val:
            input_path_obj = Path(input_val)
            if input_path_obj.is_dir():
                # 폴더 모드: 내부 파일 열거
                exts = ['*.jpg', '*.jpeg', '*.png', '*.webp', '*.mp4', '*.avi', '*.mov', '*.mkv']
                input_files = []
                for ext in exts:
                    input_files.extend(input_path_obj.glob(ext))
                input_files = [str(f) for f in input_files]
            else:
                input_files = [input_val]
        else:
            input_files = []

        output_dir = settings.get('output', settings.get('output_dir', ''))
        transparent = settings.get('transparent', False)
        max_bbox_percent = float(settings.get('max_bbox', settings.get('max_bbox_percent', 5.0)))
        force_format = settings.get('format', settings.get('force_format', ''))
        overwrite = settings.get('overwrite', False)
        detection_prompt = settings.get('detection_prompt', 'watermark')
        detection_skip = int(settings.get('detection_skip', 1))
        fade_in = float(settings.get('fade_in', 0.0))
        fade_out = float(settings.get('fade_out', 0.0))
        process_mode = settings.get('process_mode', 'auto')
        manual_mask_data = settings.get('manual_mask_data', None)

        # 다중 구간 지원 (Multi-range support)
        manual_ranges = settings.get('manual_ranges', [])

        # 구간 선택(Segment Selection) 설정 읽기 (legacy fallback)
        manual_range_start = int(settings.get('manualRangeStart', 0))
        manual_range_end = int(settings.get('manualRangeEnd', 0))
        manual_range_active = bool(settings.get('manualRangeActive', False))

        if not input_files:
            self._call_js('updateLog', "처리할 파일이 없습니다. ⚠️")
            return

        if not self.model_manager or not self.florence_model:
            success = self.load_models()
            if success is not True:
                return

        # Process multi-range masks
        manual_mask_paths = []
        if manual_ranges and len(manual_ranges) > 0:
            self._call_js('updateLog', f"다중 구간 처리: {len(manual_ranges)}개 구간")
            for idx, range_data in enumerate(manual_ranges):
                mask_data = range_data.get('maskData')
                if mask_data:
                    try:
                        # data:image/png;base64,... 헤더 제거
                        if ',' in mask_data:
                            mask_data = mask_data.split(',')[1]

                        with tempfile.NamedTemporaryFile(suffix=f'_range{idx}.png', delete=False) as f:
                            f.write(base64.b64decode(mask_data))
                            manual_mask_paths.append({
                                'path': f.name,
                                'start': range_data.get('start', 0),
                                'end': range_data.get('end', 0)
                            })
                        logger.info(f"Range {idx+1} mask saved: frames {range_data.get('start')}-{range_data.get('end')}")
                    except Exception as e:
                        logger.error(f"Error saving range {idx+1} mask: {str(e)}")
                        self._call_js('updateLog', f"구간 {idx+1} 마스크 오류: {e}")
        else:
            # Legacy single mask mode
            manual_mask_path = None
            if manual_mask_data:
                try:
                    # data:image/png;base64,... 헤더 제거
                    if ',' in manual_mask_data:
                        manual_mask_data = manual_mask_data.split(',')[1]

                    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                        f.write(base64.b64decode(manual_mask_data))
                        manual_mask_path = f.name
                    logger.info(f"Manual mask saved to {manual_mask_path}")
                except Exception as e:
                    logger.error(f"Error saving manual mask: {str(e)}")
                    self._call_js('updateLog', f"수동 마스크 처리 오류: {e}")

        total_files = len(input_files)
        for i, file_path in enumerate(input_files):
            try:
                p_in = Path(file_path)
                p_out_dir = Path(output_dir) if output_dir else p_in.parent
                
                if not p_out_dir.exists():
                    p_out_dir.mkdir(parents=True, exist_ok=True)
                
                output_file = p_out_dir / p_in.name
                
                if is_video_file(p_in):
                    if force_format and force_format.upper() in ["MP4", "AVI"]:
                        output_file = output_file.with_suffix(f".{force_format.lower()}")
                    elif output_file.suffix.lower() not in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
                        output_file = output_file.with_suffix(".mp4")
                elif force_format and force_format.upper() in ["PNG", "JPG", "JPEG", "WEBP"]:
                    output_file = output_file.with_suffix(f".{force_format.lower()}")
                
                self._call_js('updateLog', f"처리 중 ({i+1}/{total_files}): {p_in.name} 🔄")
                
                # 진행률 범위 계산 (전체 파일 대비)
                current_offset = (i / total_files) * 100
                current_scale = 1 / total_files
                
                # Throttle progress updates
                last_p = -1
                def progress_callback(p):
                    nonlocal last_p
                    # p는 한 파일 내에서의 0~100 값
                    overall_p = int(current_offset + p * current_scale)
                    if overall_p != last_p:
                        last_p = overall_p
                        self._call_js('updateProgress', overall_p)

                # handle_one 호출
                # remwm.py의 handle_one은 Path 객체를 기대함

                # Multi-range mode: pass manual_mask_paths instead of single mask
                if manual_mask_paths:
                    handle_one(
                        image_path=p_in,
                        output_path=output_file,
                        florence_model=self.florence_model,
                        florence_processor=self.florence_processor,
                        model_manager=self.model_manager,
                        device=self.device,
                        transparent=transparent,
                        max_bbox_percent=max_bbox_percent,
                        force_format=force_format,
                        overwrite=overwrite,
                        detection_prompt=detection_prompt,
                        detection_skip=detection_skip,
                        fade_in=fade_in,
                        fade_out=fade_out,
                        progress_offset=0, # callback에서 offset 처리함
                        progress_scale=100,
                        manual_mask_path=None,  # Not used in multi-range mode
                        process_mode=process_mode,
                        progress_callback=progress_callback,
                        manual_range_start=0,
                        manual_range_end=0,
                        manual_range_active=False,
                        manual_mask_ranges=manual_mask_paths  # New parameter
                    )
                else:
                    # Legacy single mask mode
                    handle_one(
                        image_path=p_in,
                        output_path=output_file,
                        florence_model=self.florence_model,
                        florence_processor=self.florence_processor,
                        model_manager=self.model_manager,
                        device=self.device,
                        transparent=transparent,
                        max_bbox_percent=max_bbox_percent,
                        force_format=force_format,
                        overwrite=overwrite,
                        detection_prompt=detection_prompt,
                        detection_skip=detection_skip,
                        fade_in=fade_in,
                        fade_out=fade_out,
                        progress_offset=0, # callback에서 offset 처리함
                        progress_scale=100,
                        manual_mask_path=manual_mask_path,
                        process_mode=process_mode,
                        progress_callback=progress_callback,
                        manual_range_start=manual_range_start,
                        manual_range_end=manual_range_end,
                        manual_range_active=manual_range_active
                    )
                
                self._call_js('updateLog', f"완료 ({i+1}/{total_files}): {p_in.name} ✅")
                
            except Exception as e:
                logger.error(f"Error processing {file_path}: {str(e)}")
                self._call_js('updateLog', f"오류 발생 ({p_in.name}): {str(e)} ❌")

        # Cleanup temporary mask files
        if manual_mask_paths:
            for mask_info in manual_mask_paths:
                try:
                    if os.path.exists(mask_info['path']):
                        os.remove(mask_info['path'])
                except:
                    pass
        elif 'manual_mask_path' in locals() and manual_mask_path and os.path.exists(str(manual_mask_path)):
            try:
                os.remove(manual_mask_path)
            except:
                pass

        self._call_js('updateLog', "모든 작업이 완료되었습니다! 🎉")
        self._call_js('onProcessingComplete')


    def get_version(self):
        return "1.2.0"

    def get_video_info(self, video_path):
        """비디오 정보를 반환합니다 (총 프레임 수, FPS 등)"""
        try:
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                return {"error": "Failed to open video"}

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total_frames / fps if fps > 0 else 0

            cap.release()

            return {
                "total_frames": total_frames,
                "fps": fps,
                "width": width,
                "height": height,
                "duration": duration
            }
        except Exception as e:
            logger.error(f"Error getting video info: {str(e)}")
            return {"error": str(e)}

    def get_video_frame(self, video_path, frame_number):
        """특정 프레임을 base64 이미지로 반환합니다"""
        try:
            import cv2
            import base64

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                return {"error": "Failed to open video"}

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ret, frame = cap.read()
            cap.release()

            if not ret:
                return {"error": f"Failed to read frame {frame_number}"}

            # Convert to RGB and encode as JPEG
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            from PIL import Image
            import io
            img = Image.fromarray(frame_rgb)
            buffer = io.BytesIO()
            img.save(buffer, format='JPEG', quality=85)
            img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

            return {
                "frame_number": frame_number,
                "image": f"data:image/jpeg;base64,{img_base64}"
            }
        except Exception as e:
            logger.error(f"Error getting video frame: {str(e)}")
            return {"error": str(e)}

    def get_static_info(self):
        """
        시스템 정보를 반환합니다. (CUDA 사용 가능 여부 등)
        """
        import torch
        import subprocess

        
        ffmpeg_available = False
        try:
            subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, shell=True)
            ffmpeg_available = True
        except:
            pass
            
        return {
            "cuda": torch.cuda.is_available(),
            "device": self.device,
            "ffmpeg": ffmpeg_available,
            "version": self.get_version()
        }

    def get_config(self):
        """사용자 설정을 로드합니다."""
        config_path = Path(__file__).parent / "ui" / "config.user.json"
        if config_path.exists():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load user config: {e}")
        return {}

    def save_config(self, config):
        """사용자 설정을 저장합니다."""
        config_path = Path(__file__).parent / "ui" / "config.user.json"
        try:
            # stringify된 경우 object로 변환
            if isinstance(config, str):
                config = json.loads(config)
            
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=4, ensure_ascii=False)
            logger.info("Configuration saved to config.user.json")
            return True
        except Exception as e:
            logger.error(f"Failed to save config: {e}")
            return False

    def get_dynamic_info(self):
        """시스템 리소스 정보를 반환합니다."""
        try:
            import psutil
            return {
                "ram_percent": psutil.virtual_memory().percent,
                "cpu_percent": psutil.cpu_percent()
            }
        except:
            return {"ram_percent": 0, "cpu_percent": 0}

    def preview_detection(self, params_json):
        """
        In-process preview: 이미 로드된 Florence-2 모델을 재사용해 워터마크를 감지하고
        Base64 이미지+감지 결과를 반환합니다. (subprocess 없이 빠르게 처리)
        """
        import numpy as np
        import cv2
        from PIL import Image, ImageDraw
        from remwm import is_video_file, detect_only
        
        try:
            params = json.loads(params_json) if isinstance(params_json, str) else params_json
            input_str = params.get('input', '')
            detection_prompt = params.get('detection_prompt', 'watermark')
            max_bbox_percent = float(params.get('max_bbox', 10.0))
            logger.info(f"Detection preview requested for: {input_str}")

            if not input_str:
                return {"error": "No input path provided"}

            # 모델이 로드되지 않았으면 먼저 로드
            if not self.florence_model:
                self._call_js('updateLog', "미리보기를 위해 모델 로딩 중... 잠시 기다려 주세요 🚀")
                success = self.load_models()
                if success is not True:
                    return {"error": f"Model loading failed: {success}"}

            input_path = Path(input_str)
            if not input_path.exists():
                return {"error": f"File not found: {input_str}"}

            # 비디오면 중간 프레임 추출, 이미지면 그대로 열기
            import random
            if input_path.is_dir():
                images = list(input_path.glob("*.[jp][pn]g")) + list(input_path.glob("*.webp"))
                videos = list(input_path.glob("*.mp4")) + list(input_path.glob("*.avi")) + list(input_path.glob("*.mov"))
                files = images + videos
                if not files:
                    return {"error": "No supported files found in directory"}
                sample_path = random.choice(files)
            else:
                sample_path = input_path

            if is_video_file(sample_path):
                cap = cv2.VideoCapture(str(sample_path))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_frames // 2))
                ret, frame = cap.read()
                cap.release()
                if not ret:
                    return {"error": f"Could not read frame from video: {sample_path}"}
                pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                source_type = "video"
            else:
                pil_image = Image.open(sample_path).convert("RGB")
                source_type = "image"

            # Florence-2로 감지 실행 (detect_only가 감지+필터링을 한번에 처리)
            from remwm import detect_only
            detections = detect_only(pil_image, self.florence_model, self.florence_processor, self.device, max_bbox_percent, detection_prompt)

            # 감지 영역을 이미지에 그리기
            draw_img = pil_image.copy()
            draw = ImageDraw.Draw(draw_img)
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                color = (0, 255, 0) if det["accepted"] else (255, 0, 0)
                draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                label = f"{det['area_percent']:.1f}%"
                draw.text((x1, max(0, y1 - 15)), label, fill=color)

            # Base64 변환 (data URI prefix 포함)
            buffer = BytesIO()
            draw_img.save(buffer, format="PNG")
            img_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

            return {
                "image": f"data:image/png;base64,{img_b64}",
                "detections": detections,
                "source": str(sample_path),
                "source_type": source_type,
                "prompt_used": detection_prompt,
                "max_bbox_percent": max_bbox_percent
            }
        except Exception as e:
            logger.exception("Unexpected error during preview")
            return {"error": str(e)}


def main():
    api = WatermarkRemoverGUI()
    
    # GUI HTML 파일 경로
    html_path = Path(__file__).parent / "ui" / "index.html"
    
    window = webview.create_window(
        'Esemie Watermark Remover AI', 
        str(html_path), 
        js_api=api,
        width=1100,
        height=900,
        resizable=True
    )
    api.set_window(window)
    webview.start(debug=False)

if __name__ == '__main__':
    main()
