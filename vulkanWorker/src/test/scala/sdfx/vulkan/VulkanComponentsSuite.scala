package sdfx.vulkan

import java.nio.file.{Files, Path}
import scala.jdk.CollectionConverters.*
import scala.util.Using
import sdfx.core.model.DiffusionProfile
import sdfx.core.protocol.{EngineError, LoadModelRequest, Json}

final class VulkanComponentsSuite extends munit.FunSuite:
  private def fixture(run: Path => Unit): Unit =
    val root = Files.createTempDirectory("モデル assets ")
    try run(root)
    finally
      val paths = Using.resource(Files.walk(root))(_.iterator.asScala.toVector)
      paths.reverse.foreach(Files.delete)

  private def touch(root: Path, name: String): Path =
    val path = root.resolve(name)
    Files.createDirectories(path.getParent)
    Files.createFile(path)

  test("Anima companions follow Forge folders and arbitrary diffusion filenames") {
    fixture { root =>
      val path = touch(root, "Stable-diffusion/作例/mymodel.safetensors")
      val llm = touch(root, "text_encoder/qwen_3_06b_base.safetensors")
      val vae = touch(root, "VAE/qwen_image_vae.safetensors")
      touch(root, "text_encoder/qwen3.5_9b_int8_convrot.safetensors")
      val req = LoadModelRequest(path.toString)
      val files = VulkanComponents.resolve(path, "Anima", req)
      assertEquals(files.map((k,v) => k -> Path.of(v)), Map("llm" -> llm, "vae" -> vae))
      val options = VulkanConditioning.options(req, "Vulkan0").withTransformerComponents(files.asJava)
      assertEquals(options.withTinyPreview("preview").components().asScala.toMap, files)
      assertEquals(Path.of(options.vae()), vae)
      assertEquals(options.placement(), "Vulkan0")
      assertEquals(options.weights(), "")
      assertEquals(VulkanComponents.resolve(path, "SDXL", req), Map.empty[String, String])
    }
  }

  test("GGUF, ambiguity and explicit file selection share the wire format") {
    fixture { root =>
      val path = touch(root, "diffusion_models/z_image_turbo-Q4_K.gguf")
      val llm = touch(root, "text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
      val vae = touch(root, "vae/ae.safetensors")
      val req = LoadModelRequest(path.toString)
      assertEquals(VulkanComponents.resolve(path, "Z-Image", req)("llm"), llm.toString)
      touch(root, "text_encoders/qwen_3_4b.safetensors")
      val error = intercept[EngineError](VulkanComponents.resolve(path, "Z-Image", req))
      assert(error.message.contains("Multiple files"))
      val custom = touch(root, "other decoder.safetensors")
      val manual = req.copy(vaePath = Some(custom.toString),
        componentPaths = Map("z_image" -> Map("llm" -> llm.toString, "vae" -> vae.toString)))
      assertEquals(Json.fromJs[LoadModelRequest](Json.toJs(manual)), manual)
      assertEquals(VulkanComponents.resolve(path, "Z-Image", manual), Map("llm" -> llm.toString, "vae" -> custom.toString))
    }
  }

  test("MOSS requires its own tokenizer and accepts quantized Qwen3.5") {
    fixture { root =>
      val path = touch(root, "Stable-diffusion/moss-image/moss_image_sft.safetensors")
      touch(root, "text_encoder/qwen3.5_9b_int8_convrot.safetensors")
      touch(root, "VAE/flux2-vae.safetensors")
      val req = LoadModelRequest(path.toString)
      val error = intercept[EngineError](VulkanComponents.resolve(path, "MOSS-Image", req))
      assert(error.message.contains("tokenizer.json"))
      val tokenizer = touch(root, "tokenizers/moss-image/tokenizer.json")
      assertEquals(VulkanComponents.resolve(path, "MOSS-Image", req)("tokenizer"), tokenizer.toString)
    }
  }

  test("FLUX.1 uses separate CLIP and T5 encoders, never arbitrary native options") {
    fixture { root =>
      val path = touch(root, "checkpoints/flux1-schnell.gguf")
      touch(root, "clip/clip_l.safetensors")
      touch(root, "clip/t5xxl_fp16.safetensors")
      touch(root, "vae/ae.safetensors")
      val req = LoadModelRequest(path.toString)
      assertEquals(VulkanComponents.resolve(path, "Flux", req).keySet, Set("clip_l", "t5xxl", "vae"))
      intercept[EngineError](VulkanComponents.resolve(path, "Flux", req.copy(componentPaths = Map("flux" -> Map("backend" -> "cpu")))))
    }
  }

  test("bundled transformers retain native precision and MOSS still resolves its tokenizer") {
    fixture { root =>
      val path = touch(root, "checkpoints/full.safetensors")
      def bundle(encoder: String): Unit =
        val keys = Seq("first_stage_model.decoder.conv_in.weight", "text_encoders." + encoder + ".weight")
        val header = ujson.write(ujson.Obj.from(keys.zipWithIndex.map { (key, i) =>
          key -> ujson.Obj("dtype" -> "U8", "shape" -> ujson.Arr(1), "data_offsets" -> ujson.Arr(i, i+1))
        })).getBytes(java.nio.charset.StandardCharsets.UTF_8)
        val bytes = java.nio.ByteBuffer.allocate(8 + header.length + 2).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        Files.write(path, bytes.putLong(header.length.toLong).put(header).array())
      bundle("qwen")
      val req = LoadModelRequest(path.toString)
      val files = VulkanComponents.resolve(path, "Anima", req)
      assertEquals(files, Map.empty[String, String])
      val base = VulkanConditioning.options(req, "Vulkan0")
      assertEquals(base.withTransformerComponents(files.asJava).weights(), "")
      assertEquals(base.weights(), "f16")
      val tokenizer = touch(root, "tokenizers/tokenizer_qwen3.5.json")
      assertEquals(VulkanComponents.resolve(path, "MOSS-Image", req), Map("tokenizer" -> tokenizer.toString))
      bundle("gemma2_2b")
      val error = intercept[EngineError](VulkanComponents.resolve(path, "Z-Image", req))
      assert(error.message.contains("Lumina 2"))
    }
  }

  test("Qwen Image and Klein 9B resolve distinct encoders and VAEs") {
    fixture { root =>
      val path = touch(root, "unet/model.gguf")
      val qwen = touch(root, "text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors")
      val klein = touch(root, "text_encoders/qwen3_8b-Q4_K_M.gguf")
      touch(root, "vae/qwen_image_vae.safetensors")
      touch(root, "vae/flux2-vae.sft")
      val req = LoadModelRequest(path.toString)
      assertEquals(VulkanComponents.resolve(path, "Qwen Image", req)("llm"), qwen.toString)
      val path9 = touch(root, "unet/klein-9B.gguf")
      assertEquals(VulkanComponents.resolve(path9, "Flux.2 klein", req.copy(path = path9.toString))("llm"), klein.toString)
    }
  }

  test("quantized FLUX and Qwen Image releases resolve their own companions in a shared model root") {
    fixture { root =>
      val clip = touch(root, "text_encoders/clip_l.safetensors")
      val t5 = touch(root, "text_encoders/t5-v1_1-xxl-encoder-Q4_K_M.gguf")
      val qwen = touch(root, "text_encoders/Qwen2.5-VL-7B-Instruct.Q4_K_M.gguf")
      val klein = touch(root, "text_encoders/Qwen3-8B-Q4_K_M.gguf")
      touch(root, "text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
      val ae = touch(root, "vae/ae.safetensors")
      val flux2 = touch(root, "vae/flux2-vae.safetensors")
      val qwenVae = touch(root, "vae/qwen_image_vae.safetensors")
      def check(file: String, family: String, steps: Int, cfg: Double, expected: Map[String, Path]): Unit =
        val path = touch(root, s"diffusion_models/$file")
        val files = VulkanComponents.resolve(path, family, LoadModelRequest(path.toString))
        assertEquals(files.map((k, v) => k -> Path.of(v)), expected)
        assertEquals(DiffusionProfile.sampling(family, file), Some(DiffusionProfile.Sampling(steps, cfg)))
      val flux = Map("clip_l" -> clip, "t5xxl" -> t5, "vae" -> ae)
      check("flux1-schnell-q4_k.gguf", "Flux", 4, 1, flux)
      check("flux1-dev-q4_k.gguf", "Flux", 20, 1, flux)
      check("flux-2-klein-9b-Q4_0.gguf", "Flux.2 klein", 4, 1, Map("llm" -> klein, "vae" -> flux2))
      check("Qwen_Image-Q4_0.gguf", "Qwen Image", 20, 4, Map("llm" -> qwen, "vae" -> qwenVae))
    }
  }

  test("the optional Vulkan VRAM budget accepts only a single non-negative integer GiB value") {
    for raw <- Seq(null, "", "  ", "0") do assertEquals(VulkanInference.parseVramBudget(raw), 0)
    assertEquals(VulkanInference.parseVramBudget(" 4 "), 4)
    for raw <- Seq("-1", "1.5", "Vulkan0=2", "4,cpu=2", "2147483648") do
      intercept[IllegalArgumentException](VulkanInference.parseVramBudget(raw))
  }

  test("defaults distinguish architectures and distilled variants") {
    import DiffusionProfile.*
    assertEquals(sampling("Anima", "arbitrary"), Some(Sampling(20,4)))
    assertEquals(sampling("Z-Image", "Z-Image-Turbo-Q4_K"), Some(Sampling(9,1)))
    assertEquals(sampling("Z-Image", "z-image-base"), Some(Sampling(20,4)))
    assertEquals(sampling("sdxl", "animagine-xl"), Some(Sampling(20,7,1024,"DPM++ 2M")))
    assertEquals(find("Flux.2 klein", "klein-9B").map(_.id), Some("klein9"))
    assertEquals(find("Flux.2 klein", "klein-4B").map(_.id), Some("klein4"))
    assertEquals(find("Flux.2 klein", "9b/base/klein-4B").map(_.id), Some("klein4"))
    assertEquals(sampling("Flux.2 klein", "base\\klein-4B"), Some(Sampling(4,1)))
  }
