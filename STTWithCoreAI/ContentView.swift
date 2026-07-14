//
//  ContentView.swift
//  PrivateTranscriber
//
//  Created by Itsuki on 2026/07/13.
//

import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @State private var model: WhisperModel?
    @State private var loading: Bool = false
    @State private var error: Error?
    @State private var url: URL?
    @State private var showImporter: Bool = false
    @State private var transcription: String?

    var body: some View {
        VStack(spacing: 24) {
            Text("STT With CoreAI")
                .fontWeight(.bold)
                .font(.title2)
            VStack(spacing: 8) {
                Button(
                    action: {
                        showImporter = true
                    },
                    label: {
                        Text("Import Audio File")
                    }
                )
                Text(
                    " (mono required, sample rate will be converted automatically)"
                )
                .font(.subheadline)

            }
            if let url {
                
                Button(
                    action: {
                        self.transcribe(url: url)
                    },
                    label: {
                        HStack {
                            Text("Transcribe \(url.lastPathComponent)")
                            if loading {
                                ProgressView()
                                    .controlSize(.mini)
                            }
                        }
                    }
                )
            }

            if let error {
                Text(error.localizedDescription)
                    .foregroundStyle(.red)
            }

            if let transcription {
                Text("**Transcription**: \(transcription)")
            }
        }
        .disabled(loading)
        .task {
            do {
                try await self.loadModel()
            } catch (let error) {
                print(error)
                self.error = error
            }
        }
        .fileImporter(
            isPresented: $showImporter,
            allowedContentTypes: [.wav],
            onCompletion: {
                switch $0 {
                case .success(let url):
                    self.url = url
                case .failure(let error):
                    self.error = error
                }
            }
        )
        .padding(.all, 48)
    }

    func loadModel() async throws {
        let directory = Bundle.main.url(
            forResource: "Model",
            withExtension: ""
        )!

        let modelURL = directory.appending(
            path: "whisper-large-v3-turbo_float32.aimodel"
        )
        let vocabURL = directory.appending(path: "vocab.json")
        let addedTokenURL = directory.appending(path: "added_tokens.json")

        let model = try await WhisperModel(
            modelURL: modelURL,
            vocabURL: vocabURL,
            addedTokenURL: addedTokenURL
        )
        self.model = model
    }

    func transcribe(url: URL) {
        guard let model else {
            print("Model not ready yet")
            return
        }
        self.error = nil
        self.loading = true
        self.transcription = nil
        Task {
            do {
                let result = try await model.generate(audio: url)
                print(result)
                self.transcription = result
            } catch (let error) {
                print(error)
                self.error = error
            }
            self.loading = false
        }
    }
}
