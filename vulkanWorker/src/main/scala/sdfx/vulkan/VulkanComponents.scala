package sdfx.vulkan

import java.nio.file.{Files, Path}
import java.util.Locale
import scala.jdk.CollectionConverters.*
import scala.util.Using
import scala.util.control.NonFatal
import sdfx.core.model.DiffusionProfile
import sdfx.core.model.DiffusionProfile.Slot
import sdfx.core.protocol.LoadModelRequest

/** Resolve only known companion filenames. A checkpoint cannot provide paths or native options. */
private[vulkan] object VulkanComponents:
  import VulkanProtocol.invalid

  private def normalized(value: String) = value.toLowerCase(Locale.ROOT).replaceAll("[-_ .]", "")
  private val layouts = Set("stablediffusion", "checkpoints", "diffusionmodels", "unet")
  private val weights = Set("gguf", "safetensors", "sft")
  private val precision = "(?:bf16|fp16|fp32|fp8.*|f16|f32|int8convrot|[iq]*q[0-9].*)"

  private def matches(path: Path, slot: Slot): Boolean =
    val name = path.getFileName.toString
    val dot = name.lastIndexOf('.')
    if slot.id == "tokenizer" then name.equalsIgnoreCase("tokenizer.json") || name.equalsIgnoreCase("tokenizer_qwen3.5.json")
    else if dot < 0 || !weights(name.substring(dot + 1).toLowerCase(Locale.ROOT)) then false
    else
      val stem = normalized(name.take(dot))
      slot.stems.exists { s =>
        val prefix = normalized(s)
        stem == prefix || (stem.startsWith(prefix) && stem.drop(prefix.length).matches(precision))
      }

  private def directories(checkpoint: Path, slot: Slot): Seq[Path] =
    val here = checkpoint.getParent
    val root = Iterator.iterate(here)(_.getParent).take(5).takeWhile(_ != null)
      .find(p => Option(p.getFileName).exists(n => layouts(normalized(n.toString))))
      .flatMap(p => Option(p.getParent))
    val children = slot.id match
      case "vae" => Seq("vae", "VAE")
      case "tokenizer" => Seq("tokenizers/moss-image", "tokenizer", "tokenizers")
      case _ => Seq("text_encoders", "text_encoder", "clip")
    (Seq(here) ++ (Seq(here) ++ root).flatMap(base => children.map(base.resolve))).distinct

  private def discover(checkpoint: Path, label: String, slot: Slot): String =
    val dirs = directories(checkpoint, slot)
    val found = dirs.filter(Files.isDirectory(_)).flatMap { dir =>
      Using.resource(Files.list(dir)) { paths =>
        paths.iterator().asScala.filter(p => p != checkpoint && matches(p, slot) && Files.isRegularFile(p)).toVector
      }
    }.distinct
    val configure = s"Settings → Model folders → Model components → $label"
    found match
      case Seq(path) => path.toString
      case Nil =>
        val file = slot.stems.head + (if slot.id == "tokenizer" then ".json" else ".safetensors")
        invalid(s"$label requires ${slot.label} (e.g. $file). Choose the file in $configure.")
      case _ => invalid(s"Multiple files match ${slot.label}. Choose one in $configure.")

  // Some community checkpoints bundle all three models. Preserve their single-file load route.
  private def bundled(path: Path, kind: String): Boolean =
    if !path.getFileName.toString.toLowerCase(Locale.ROOT).endsWith(".safetensors") then false
    else
      try Using.resource(tools.CheckpointIO.open(path)) { file =>
        val keys = file.tensors.keys
        // The native probe also reports Z-Image for Lumina 2's cap_embedder.
        if kind == "Z-Image" && keys.exists(_.startsWith("text_encoders.gemma2_2b.")) then
          invalid("This Gemma 2 checkpoint uses Lumina 2, which this Vulkan worker does not support.")
        keys.exists(k => k.startsWith("first_stage_model.decoder.") || k.startsWith("vae.decoder.")) &&
          keys.exists(k => k.startsWith("text_encoders.") || k.startsWith("cond_stage_model.") || k.startsWith("conditioner.embedders."))
      }
      catch
        case e: sdfx.core.protocol.EngineError => throw e
        case NonFatal(_) => false // Native loader also handles tensor types outside the editor's subset.

  def resolve(path: Path, kind: String, req: LoadModelRequest): Map[String, String] =
    DiffusionProfile.find(kind, path.getFileName.toString) match
      case None => Map.empty
      case Some(profile) =>
        val packaged = bundled(path, kind)
        val overrides = req.componentPaths.getOrElse(profile.id, Map.empty)
        val unknown = overrides.keySet -- profile.slots.map(_.id)
        if unknown.nonEmpty then invalid(s"Invalid ${profile.label} component: ${unknown.head}")
        profile.slots.filter(s => !packaged || s.id == "tokenizer").map { slot =>
          val explicit = req.vaePath.filter(_ => slot.id == "vae").orElse(overrides.get(slot.id).filterNot(_.isBlank))
          val file = explicit.fold(discover(path, profile.label, slot))(p => VulkanConditioning.file(p, slot.label))
          if Path.of(file) == path then invalid(s"${slot.label} cannot be the diffusion checkpoint")
          slot.id -> file
        }.toMap
