import unittest
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
from fast_image_processor import FastImageProcessor
from vision_cache import VisionCache


def reference():
    return SimpleNamespace(do_resize=True, do_rescale=True, do_normalize=True,
        do_convert_rgb=True, resample=3, size={"shortest_edge":65536,"longest_edge":230400},
        patch_size=16,merge_size=2,temporal_patch_size=2,rescale_factor=1/255,
        image_mean=[.5]*3,image_std=[.5]*3)


class FastProcessorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.proc=FastImageProcessor(reference(),"cpu")

    def test_layout_and_rgb(self):
        x=np.zeros((360,640,3),dtype=np.uint8)
        x[:,:,0]=255
        out=self.proc([x,Image.fromarray(x)])
        self.assertEqual(out["image_grid_thw"].tolist(),[[1,22,40]]*2)
        self.assertEqual(out["pixel_values"].shape,(1760,1536))
        channels=out["pixel_values"].reshape(-1,3,2,16,16)
        self.assertTrue(torch.all(channels[:,0]==1))
        self.assertTrue(torch.all(channels[:,1:]==-1))

    def test_reject_bad_inputs(self):
        for x in [[],[np.zeros((10,10,4),dtype=np.uint8)],
                  [torch.zeros(3,10,10)],[Image.new("L",(640,360))]]:
            with self.assertRaises(ValueError):self.proc(x)

    def test_real_cache_and_resolution_miss(self):
        encoded=[]
        def encode(b):
            encoded.append(len(b["image_grid_thw"]))
            n=int((b["image_grid_thw"].prod(-1)//4).sum())
            return torch.ones(n,8)
        cache=VisionCache(self.proc,encode,max_bytes=1024**2)
        a=Image.new("RGB",(640,360));b=Image.new("RGB",(640,360),(1,2,3))
        cold=cache([a,b]);warm=cache([a,b])
        self.assertTrue(torch.equal(cold["image_embeds"],warm["image_embeds"]))
        self.assertEqual(encoded,[2])
        self.assertEqual((cache.hits,cache.misses),(2,2))
        cache([a.resize((320,180))]);self.assertEqual(encoded,[2,1])
        self.assertLessEqual(cache.bytes,cache.max_bytes)
        cache.clear();self.assertEqual(cache.bytes,0)

if __name__=="__main__":unittest.main()
