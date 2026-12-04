"""단독 스크립트용 녹화 카메라 (Kit render product + rgb annotator). AppLauncher(enable_cameras=True) 뒤, sim.step(render=True) 로 쓴다."""
import numpy as np


class RecCam:
    def __init__(self, name, eye, look, W=1280, H=720, focal=18.0):
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom
        self.W, self.H, self._Gf, self._UsdGeom = W, H, Gf, UsdGeom
        self.path = "/World/RecCam_" + "".join(c if c.isalnum() else "_" for c in name)
        cam = UsdGeom.Camera.Define(omni.usd.get_context().get_stage(), self.path)
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(20.955 * H / W)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        self.xf = UsdGeom.Xformable(cam.GetPrim())
        self.xf.ClearXformOpOrder()
        self.op = self.xf.AddTransformOp()
        self.move(eye, look)
        rp = rep.create.render_product(self.path, (W, H))
        self.ann = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.ann.attach([rp])

    def move(self, eye, look, up=(0.0, 0.0, 1.0)):
        Gf = self._Gf
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, look)), Gf.Vec3d(*up))
        self.op.Set(view.GetInverse())

    def rgb(self, tries=5):
        import omni.kit.app
        for _ in range(tries):                                       # render product 가 처음엔 빈 데이터를 준다
            omni.kit.app.get_app().update()
            d = self.ann.get_data()
            if (d.get("data", []) if isinstance(d, dict) else d) is not None and np.asarray(
                    d.get("data", []) if isinstance(d, dict) else d).size:
                break
        d = np.asarray(d.get("data", []) if isinstance(d, dict) else d, dtype=np.uint8)
        if d.size == 0:
            return np.zeros((self.H, self.W, 3), np.uint8)
        return d.reshape(self.H, self.W, -1)[:, :, :3].copy()


def label(img, text, size=30):
    """왼쪽 위 검은 띠에 노란 글씨 (영문)."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    lines = text.count("\n") + 1
    dr.rectangle((0, 0, im.width, 14 + lines * (size + 6)), fill=(0, 0, 0))
    dr.multiline_text((12, 8), text, fill=(255, 230, 80), spacing=6, font_size=size)
    return np.asarray(im)
