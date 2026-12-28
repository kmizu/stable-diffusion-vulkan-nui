package sdfx.ui.vm

import sdfx.core.model.DiffusionProfile
import sdfx.core.protocol.{EngineError, Protocol}

/** Tracks checkpoint selections separately from unrelated VAE and style loads. */
private[ui] final class CheckpointLoadRecovery:
  private var epoch = 0L

  def beginCheckpoint(): Long =
    epoch += 1
    epoch

  /** Any explicit style checkpoint is a newer choice, even if its UI label already matches. */
  def beginStyleCheckpoint(current: String, target: String): Boolean =
    val changesCheckpoint = target.nonEmpty && current != target
    if target.nonEmpty then beginCheckpoint()
    changesCheckpoint

  def currentEpoch: Long = epoch

  /** A late style failure must not overwrite a newer checkpoint selection. */
  def canRestoreStyle(attempt: Long, originalSelection: String, selected: String): Boolean =
    attempt == epoch && originalSelection == selected

  /** A late style success is subject to the same selection ordering as a failure. */
  def canApplyStyle(attempt: Long, originalSelection: String, selected: String): Boolean =
    canRestoreStyle(attempt, originalSelection, selected)

  // VulkanComponents.discover rejects missing or ambiguous companions before backend.load.
  // Other invalid_params failures do not guarantee the old model is still available.
  private def companionRefusal(message: String): Boolean =
    DiffusionProfile.profiles.exists { profile =>
      val location = s"Settings → Model folders → Model components → ${profile.label}."
      (message.startsWith(s"${profile.label} requires ") && message.endsWith(s"). Choose the file in $location")) ||
        (message.startsWith("Multiple files match ") && message.endsWith(s". Choose one in $location"))
    }

  /** Only confirmed worker refusals known to precede the release of the old model are safe. */
  def shouldRestore(attempt: Long, requested: String, selected: String, failure: Throwable): Boolean =
    attempt == epoch && requested == selected && (failure match
      case err: EngineError if err.workerResponseConfirmed && err.code == Protocol.ErrorCodes.Unsupported =>
        err.message.startsWith("fp8_storage needs the 'gpu' VRAM mode; auto cannot confirm")
      case err: EngineError if err.workerResponseConfirmed && err.code == Protocol.ErrorCodes.InvalidParams =>
        companionRefusal(err.message)
      case _ => false)
