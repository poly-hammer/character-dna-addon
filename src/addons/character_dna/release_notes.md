## Major Changes

* Deprecated Blender 4.5 support

## Minor Changes

* Head Texture Logic now has a **Normal Format** menu between the color and normal inputs. It defaults to DirectX and also supports OpenGL.
* Added support for alternative animated mask atlas textures in Texture Logic Node
* Added `Build Control Rig` option to import UI when importing a body.dna file. Note: This only is available if you have the Character Control Rig Addon installed.

## Patch Changes

* Fixed face poses moving the eye-aim target and resetting per-eye offsets and convergence. [#97](https://github.com/orgs/poly-hammer/discussions/97#discussioncomment-19812814)

## Tests Passing On

* Unreal `5.6`, `5.7`, `5.8`, `5.9`
