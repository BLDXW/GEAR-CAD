"""Offline checks for the migrated CLI, GUI and former refinement APIs."""
import json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import gear_api, gear10, refine09, refine11
from craft091 import fixture, convert

class Migration(unittest.TestCase):
    def test_registered_adapters(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for tag,api in [('legacy09',refine09),('adaptive11',refine11)]:
                scene=root/(tag+'.json')
                gear10.save(scene,dict(initial=convert(fixture()),views=[],refinement_mode=tag))
                out=root/tag
                r=api.run(scene,out)
                self.assertTrue(r['analysis_entered'])
                self.assertEqual(r['status'],'analysis_partial')
                self.assertEqual((out/'initial.step').read_bytes(),(out/'result.step').read_bytes())
                self.assertEqual(r['additional_api_calls'],0)

    def test_gui_uses_native_craft_only(self):
        with tempfile.TemporaryDirectory() as d, patch.object(sys,'argv',['gear10.py']), patch('tkinter.Tk'), patch('tkinter.simpledialog.askinteger',return_value=5), patch('tkinter.simpledialog.askfloat',return_value=None), patch('tkinter.filedialog.askdirectory',return_value=d), patch('tkinter.messagebox.askyesno',side_effect=[True,False]), patch('gear10.ai_profile',return_value=('kimi','mock',None,'PATH')), patch('gear10.ai_config'), patch('gear10.prepare',side_effect=RuntimeError('offline')), patch('gear10.HERE',Path(d)), patch.dict(gear10.os.environ,{}):
            with self.assertRaisesRegex(RuntimeError,'offline'):
                gear10.main()
            self.assertIn('--craft',sys.argv)
            self.assertNotIn('--structural-ai',sys.argv)
            self.assertNotIn('--live',sys.argv)

    def test_old_flags_do_not_authorize_ai(self):
        with tempfile.TemporaryDirectory() as d, patch('gear10.finish',return_value={}) as finish, patch('gear10.settings') as settings:
            gear_api.main([__file__,'--adaptive11','--legacy-refine','--live','--out',str(Path(d)/'out')])
            self.assertFalse(finish.call_args.args[2].structural_ai)
            settings.assert_not_called()

    def test_missing_photos_preserves_valid_model(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'initial.py').write_text('import cadquery as cq\nresult=cq.Workplane("XY").box(3,4,5)')
            out=root/'out'
            r=gear_api.main([str(root),'--out',str(out)])
            self.assertTrue(r['analysis_entered'])
            self.assertIn('input_failure',r)
            self.assertFalse(r['numeric_committed'])
            self.assertEqual((out/'gear/initial.step').read_bytes(),(out/'gear/result.step').read_bytes())
