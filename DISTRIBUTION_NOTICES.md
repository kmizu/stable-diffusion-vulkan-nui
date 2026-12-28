# JVM binary distribution notices

The packaged application includes the following JVM libraries. The corresponding upstream license and notice texts are preserved as downloaded in `licenses/`. The table records each original source and the SHA-256 of its bytes. `THIRD_PARTY_NOTICES.md` covers the separately listed plugins. The bundled runtime has its own supplied legal files in the runtime image.

| Shipped artifacts | Version | Pinned upstream source |
| --- | --- | --- |
| `org.openjfx:javafx-base`, `javafx-graphics`, `javafx-controls`, `javafx-swing`, `javafx-media` (Windows) | 21.0.6 | [OpenJFX 21.0.6+3](https://github.com/openjdk/jfx21u/tree/5ad442749972f73caf4aa320106d9a25e866addc) |
| `org.scala-lang:scala3-library_3` | 3.3.6 | [Scala 3](https://github.com/scala/scala3/tree/7c79db9bb70b1049b7dcf9a799d6fc90a357ce3d) |
| `org.scala-lang:scala-library` | 2.13.16 | [Scala 2](https://github.com/scala/scala/tree/3f6bdaeafde17d790023cc3f299b81eaaf876ca3) |
| `com.lihaoyi:upickle_3`, `ujson_3`, `upack_3`, `upickle-implicits_3`, `upickle-core_3` | 4.1.0 | [uPickle](https://github.com/com-lihaoyi/upickle/tree/77d6f785fdf3d0054d5db06ab2714c67f02d77c3) |
| `com.lihaoyi:geny_3` | 1.1.1 | [geny](https://github.com/com-lihaoyi/geny/tree/9b290357503e5601a650bc469a072bb9a2266efb) |

The OpenJFX graphics and media modules include additional legal texts. The table includes the graphics notices and the media notices for DirectShow, GLib, GStreamer and libffi.

## Original texts and SHA-256

| Project | Local file | Original pinned URL | SHA-256 |
| --- | --- | --- | --- |
| OpenJFX | [`JVM__openjfx_LICENSE.txt`](licenses/JVM__openjfx_LICENSE.txt) | [original](https://raw.githubusercontent.com/openjdk/jfx21u/5ad442749972f73caf4aa320106d9a25e866addc/LICENSE) | `4b9abebc4338048a7c2dc184e9f800deb349366bdf28eb23c2677a77b4c87726` |
| OpenJFX | [`JVM__openjfx_ADDITIONAL_LICENSE_INFO.txt`](licenses/JVM__openjfx_ADDITIONAL_LICENSE_INFO.txt) | [original](https://raw.githubusercontent.com/openjdk/jfx21u/5ad442749972f73caf4aa320106d9a25e866addc/ADDITIONAL_LICENSE_INFO) | `a69bce275ba7a3570af6579cb0f55682cd75fedfcd49e0e8e9022270c447c916` |
| OpenJFX | [`JVM__openjfx_ASSEMBLY_EXCEPTION.txt`](licenses/JVM__openjfx_ASSEMBLY_EXCEPTION.txt) | [original](https://raw.githubusercontent.com/openjdk/jfx21u/5ad442749972f73caf4aa320106d9a25e866addc/ASSEMBLY_EXCEPTION) | `a44eb7b5caf5534c6ef536b21edb40b4d6babf91bf97d9d45596868618b2c6fb` |
| OpenJFX | [`JVM__openjfx_jpeg_fx.txt`](licenses/JVM__openjfx_jpeg_fx.txt) | [original](https://raw.githubusercontent.com/openjdk/jfx21u/5ad442749972f73caf4aa320106d9a25e866addc/modules/javafx.graphics/src/main/legal/jpeg_fx.md) | `a7bb58d9ed7f118480aaad20c318d1e5d4693ba6a4db5101903065ec5552c8b5` |
| OpenJFX | [`JVM__openjfx_mesa3d.txt`](licenses/JVM__openjfx_mesa3d.txt) | [original](https://raw.githubusercontent.com/openjdk/jfx21u/5ad442749972f73caf4aa320106d9a25e866addc/modules/javafx.graphics/src/main/legal/mesa3d.md) | `63f4e6f75caebbccb95d903fb43e46ac7111b3624d0a34f146b276d7d9e7b152` |
| OpenJFX | [`JVM__openjfx_directshow.txt`](licenses/JVM__openjfx_directshow.txt) | [original](https://raw.githubusercontent.com/openjdk/jfx21u/5ad442749972f73caf4aa320106d9a25e866addc/modules/javafx.media/src/main/legal/directshow.md) | `d847da5757a30d093db3f90a0bac9b1699a52965daa3ec5dedf3ebf14c81c698` |
| OpenJFX | [`JVM__openjfx_glib.txt`](licenses/JVM__openjfx_glib.txt) | [original](https://raw.githubusercontent.com/openjdk/jfx21u/5ad442749972f73caf4aa320106d9a25e866addc/modules/javafx.media/src/main/legal/glib.md) | `bde0b1cef025ea56f3a1811f7a8dd1d0bb217850468ca1e75b71ae11b93c8aa2` |
| OpenJFX | [`JVM__openjfx_gstreamer.txt`](licenses/JVM__openjfx_gstreamer.txt) | [original](https://raw.githubusercontent.com/openjdk/jfx21u/5ad442749972f73caf4aa320106d9a25e866addc/modules/javafx.media/src/main/legal/gstreamer.md) | `1d9bc7fcaf8b30b97b938d2dee813797743041411a3b3b6a7d543dd76b036739` |
| OpenJFX | [`JVM__openjfx_libffi.txt`](licenses/JVM__openjfx_libffi.txt) | [original](https://raw.githubusercontent.com/openjdk/jfx21u/5ad442749972f73caf4aa320106d9a25e866addc/modules/javafx.media/src/main/legal/libffi.md) | `8b7ffa48fb4b8aac3ffde9d014a4888f1b325199c4beb710d13898acf3c370bf` |
| Scala 3 | [`JVM__scala3_LICENSE.txt`](licenses/JVM__scala3_LICENSE.txt) | [original](https://raw.githubusercontent.com/scala/scala3/7c79db9bb70b1049b7dcf9a799d6fc90a357ce3d/LICENSE) | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |
| Scala 2 | [`JVM__scala2_LICENSE.txt`](licenses/JVM__scala2_LICENSE.txt) | [original](https://raw.githubusercontent.com/scala/scala/3f6bdaeafde17d790023cc3f299b81eaaf876ca3/LICENSE) | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |
| Scala 2 | [`JVM__scala2_NOTICE.txt`](licenses/JVM__scala2_NOTICE.txt) | [original](https://raw.githubusercontent.com/scala/scala/3f6bdaeafde17d790023cc3f299b81eaaf876ca3/NOTICE) | `50ce10d50898ba07e632c8913b34098521416d6eed480d44edca93bd92344a45` |
| uPickle | [`JVM__upickle_LICENSE.txt`](licenses/JVM__upickle_LICENSE.txt) | [original](https://raw.githubusercontent.com/com-lihaoyi/upickle/77d6f785fdf3d0054d5db06ab2714c67f02d77c3/LICENSE) | `fc06ee462a6d140906b364eb86b1f0c86fc9134827f7605df49b84190d1e2120` |
| geny | [`JVM__geny_LICENSE.txt`](licenses/JVM__geny_LICENSE.txt) | [original](https://raw.githubusercontent.com/com-lihaoyi/geny/9b290357503e5601a650bc469a072bb9a2266efb/LICENSE) | `f8a443667d027fd656ab15ad601b7a12489f3f8bbe0ee528b558a0b7fd1863db` |

## Windows Vulkan edition

The [stable-diffusion.cpp Windows Vulkan x64 release](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1129-f296cb0) supplies the ggml Vulkan backend, host support libraries, WebP and WebM DLLs. The build compiles `stable-diffusion.dll` from [the same source revision](https://github.com/leejet/stable-diffusion.cpp/tree/f296cb047ea358620167712e0b58ed79aae0791b) with the patches in `native/stable-diffusion/`. The package preserves all four upstream license texts alongside the DLLs in `vulkan/bin`. See `WINDOWS_VULKAN.md` for the archive digest and build instructions.

The build compiles `ncnn.dll` from [Tencent/ncnn 20261020](https://github.com/Tencent/ncnn/tree/7e36d25cb153092ba87a60530455c7376fedf452) with Vulkan enabled and links it with the pinned [glslang source](https://github.com/nihui/glslang/tree/780b6a209132dc74e99458f62ebe5fa7e57c41cf). The package includes the local `sdv-ncnn.exe` bridge, [ncnn license](licenses/tencent__ncnn.txt) and `vulkan/bin/glslang-LICENSE.txt`.

The build uses [pnnx 20261020](https://github.com/pnnx/pnnx/releases/tag/20261020) to convert the [NudeNet](licenses/notAI-tech__NudeNet.txt) detector from the [NSFW Censor extension](licenses/w-e-w__sd-webui-nudenet-nsfw-censor.txt). The package contains the converted weights and parameters under `vulkan/bin/nsfw`. The source ONNX file, pnnx executable and ONNX Runtime are excluded from this edition.

The package also includes Microsoft Visual C++ x64 CRT and OpenMP DLLs from the build machine's Visual Studio redistributable directory. See the Microsoft redistribution lists for [Visual Studio 2022](https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution) and [Visual Studio 2026](https://learn.microsoft.com/en-us/visualstudio/releases/2026/redistribution).
