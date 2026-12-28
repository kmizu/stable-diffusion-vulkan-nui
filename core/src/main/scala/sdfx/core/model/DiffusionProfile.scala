package sdfx.core.model

import java.util.Locale

/** Family names are the native metadata probe's identifiers. Filenames only select
  * variants which share an architecture (e.g. Z-Image and Z-Image Turbo). */
object DiffusionProfile:
  case class Slot(id: String, label: String, stems: String*)
  case class Profile(id: String, family: String, label: String, slots: Seq[Slot])
  case class Sampling(steps: Int, cfg: Double, side: Int = 1024, sampler: String = "Euler")

  private val qwenVae = Slot("vae", "Qwen Image VAE", "qwen_image_vae")
  private val fluxVae = Slot("vae", "FLUX.1 VAE", "ae", "flux1-vae", "flux-ae")
  private val flux2Vae = Slot("vae", "FLUX.2 VAE", "flux2-vae", "flux2_ae")
  private val qwen4 = Slot("llm", "Qwen3 4B", "qwen_3_4b", "qwen3-4B-Instruct-2507", "qwen3_4b")
  val profiles = Vector(
    Profile("anima", "Anima", "Anima", Seq(
      Slot("llm", "Qwen3 0.6B Base", "qwen_3_06b_base", "Qwen3-0.6B-Base"), qwenVae)),
    Profile("z_image", "Z-Image", "Z-Image / Turbo", Seq(qwen4, fluxVae)),
    Profile("moss_image", "MOSS-Image", "MOSS-Image", Seq(
      Slot("llm", "Qwen3.5 9B", "Qwen3.5-9B"), flux2Vae, Slot("tokenizer", "Tokenizer", "tokenizer"))),
    Profile("flux", "Flux", "FLUX.1", Seq(Slot("clip_l", "CLIP-L", "clip_l"),
      Slot("t5xxl", "T5-XXL", "t5xxl", "t5-v1_1-xxl-encoder"), fluxVae)),
    Profile("klein4", "Flux.2 klein", "FLUX.2 Klein 4B", Seq(qwen4, flux2Vae)),
    Profile("klein9", "Flux.2 klein", "FLUX.2 Klein 9B", Seq(Slot("llm", "Qwen3 8B", "qwen3_8b"), flux2Vae)),
    Profile("qwen_image", "Qwen Image", "Qwen Image", Seq(Slot("llm", "Qwen2.5-VL 7B", "Qwen2.5-VL-7B-Instruct", "qwen_2.5_vl_7b"), qwenVae))
  )

  private def filename(name: String): String =
    name.replace('\\','/').split('/').lastOption.getOrElse("").toLowerCase(Locale.ROOT)

  def find(kind: String, name: String): Option[Profile] =
    val nine = filename(name).contains("9b")
    profiles.find(p => p.family == kind && (kind != "Flux.2 klein" || (p.id == "klein9") == nine))

  def sampling(kind: String, name: String): Option[Sampling] =
    val variant = filename(name)
    if kind.toLowerCase(Locale.ROOT).contains("sdxl") then Some(Sampling(20, 7, 1024, "DPM++ 2M"))
    else find(kind, name).map { profile =>
      profile.id match
        case "z_image" if variant.contains("turbo") => Sampling(9, 1)
        case "moss_image" => Sampling(20, 3)
        case "flux" if variant.contains("schnell") => Sampling(4, 1)
        case "flux" => Sampling(20, 1)
        case "klein4" | "klein9" if !variant.contains("base") => Sampling(4, 1)
        case _ => Sampling(20, 4)
    }
