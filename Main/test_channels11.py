"""Regression tests for axial channels and finite blind cuts."""
import math
import unittest
import numpy as np
from craft091 import convert
from evidence11 import ChannelStock, BoxBores, Unsupported
from solid09 import build


def example():
    shapes = [
        dict(id="stock", type="box", size=[100,60,30]),
        dict(id="groove", type="cylinder", radius=5, height=62,
             position=[40,-1,30], rotation=[-90,0,0]),
        dict(id="blind", type="cylinder", radius=3, height=11, position=[75,30,20]),
    ]
    operation = {"id":"result","type":"difference","target":"stock","with":["groove","blind"]}
    return dict(metadata=dict(version="1.0",units="mm"),parameters={},
                geometry=dict(base_shapes=shapes,operations=[operation]),final_output="result")


class TestChannels(unittest.TestCase):
    def test_axes(self):
        data = example()
        groove = data["geometry"]["base_shapes"][1]
        for angles,axis,start in [([-90,0,0],"y",-1),([90,0,0],"y",-63),
                                  ([0,90,0],"x",40),([0,-90,0],"x",-22)]:
            groove["rotation"] = angles
            f = convert(data)[1]
            self.assertEqual((f["axis"],f["p"][axis]),(axis,start))
        groove.update(center=True,rotation=[90,0,0])
        data["metadata"]["units"]="cm"
        self.assertEqual(convert(data)[1]["p"]["y"],-320)
        groove["rotation"]=[45,0,0]
        with self.assertRaises(ValueError):
            convert(data)

    def test_geometry(self):
        plan = convert(example())
        with self.assertRaises(Unsupported):
            BoxBores(plan)
        model = ChannelStock(plan)
        self.assertEqual(model.program(model.q),plan)
        self.assertAlmostEqual(build(plan).Volume(),180000-math.pi*(25*60/2+9*10),places=4)
        q = model.q.copy()
        q[:2] = [.7,.4]
        stock,groove,blind = [f["p"] for f in model.program(q)]
        self.assertAlmostEqual(groove["z"],stock["z"]+stock["h"])
        self.assertAlmostEqual(groove["h"],72)
        self.assertAlmostEqual(groove["y"],-6)
        self.assertAlmostEqual(blind["z"],25)
        q[2]=.5
        self.assertFalse(model.valid(q))

    def test_parallel_rays(self):
        model = ChannelStock(convert(example()))
        # Along +Y, the groove is open. A neighboring ray hits stock.
        p = np.array([[[-.1,0,.13],[0,0,.13]]])
        shape = (1,2)
        hit,_,_ = model.render(model.q,p,np.array([0.,1.,0.]),np.full(shape,-.3),
                               np.full(shape,.3),np.ones(shape,bool),np.ones(shape,int))
        self.assertEqual(hit.tolist(),[[False,True]])
        # Looking down into a blind hole must see the floor, never empty space.
        p = np.array([[[.25,0,0],[0,0,0]]])
        hit,_,labels = model.render(model.q,p,np.array([0.,0.,-1.]),np.full(shape,-.15),
                                    np.full(shape,.15),np.ones(shape,bool),np.ones(shape,int))
        self.assertTrue(hit.all())
        self.assertEqual(labels.tolist(),[[7,1]])
