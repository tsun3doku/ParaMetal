import QtQuick
import QtQuick.Controls
import QtQuick.Effects
import QtQuick.Layouts
import QtQuick.Window

Item {
    id: root

    required property QtObject theme

    readonly property real devicePixelRatio: Screen.devicePixelRatio
    readonly property bool compact: width < 760
    readonly property int heroHeight: compact ? 190 : 310
    readonly property int previewHeight: compact ? 90 : 140
    readonly property int cardDescHeight: compact ? 32 : 40
    readonly property int previewImageSize: Math.round(previewHeight * devicePixelRatio)
    readonly property int horizontalPadding: compact ? 15 : 105
    readonly property int bottomPadding: compact ? 22 : 30
    readonly property int choiceSpacing: compact ? 8 : 18
    readonly property int windowWidth: Math.min(1050, width - (compact ? 20 : 48))
    readonly property int cardWidth: Math.min(170, Math.floor((windowWidth - horizontalPadding * 2 - choiceSpacing * 2) / 3))

    signal emptyGraphRequested()
    signal templateRequested(string templateId)
    signal openProjectRequested()

    focus: visible
    Keys.onEscapePressed: root.visible = false

    Rectangle {
        anchors.fill: parent
        color: root.theme.welcomeBackdrop

        MouseArea {
            anchors.fill: parent
            onClicked: root.visible = false
        }
    }

    component ChoiceCard: Button {
        id: card

        required property string titleText
        required property string previewSource
        property string spriteSource: ""
        property int spriteFrameCount: 0
        property int spriteFrameDuration: 33
        property int spriteFrameSize: 140
        property bool previewFillWidth: false

        Layout.preferredWidth: root.cardWidth
        Layout.minimumWidth: root.cardWidth
        Layout.maximumWidth: root.cardWidth
        Layout.preferredHeight: root.previewHeight + root.cardDescHeight
        Layout.minimumHeight: root.previewHeight + root.cardDescHeight
        Layout.maximumHeight: root.previewHeight + root.cardDescHeight
        padding: 0
        hoverEnabled: true

        onHoveredChanged: {
            if (spriteSource.length === 0) {
                return
            }
            if (hovered) {
                previewSprite.running = true
                previewSprite.restart()
            } else {
                previewSprite.running = false
            }
        }

        contentItem: ColumnLayout {
            spacing: 0

            Rectangle {
                id: previewArea
                Layout.fillWidth: true
                Layout.preferredHeight: root.previewHeight
                Layout.minimumHeight: root.previewHeight
                Layout.maximumHeight: root.previewHeight
                color: "transparent"

                readonly property real fittedPreviewSize: card.previewFillWidth
                    ? Math.min(previewArea.width - 2, previewArea.height * (512.0 / 361.0))
                    : root.previewHeight

                Image {
                    anchors.centerIn: parent
                    width: parent.fittedPreviewSize
                    height: width
                    source: card.previewSource
                    sourceSize.width: root.previewImageSize
                    sourceSize.height: root.previewImageSize
                    fillMode: Image.PreserveAspectFit
                    smooth: true
                    mipmap: true
                    opacity: 0.88
                    visible: !(card.hovered && card.spriteSource.length > 0)
                }

                AnimatedSprite {
                    id: previewSprite
                    anchors.centerIn: parent
                    width: parent.fittedPreviewSize
                    height: width
                    source: card.spriteSource
                    frameCount: card.spriteFrameCount
                    frameWidth: card.spriteFrameSize
                    frameHeight: card.spriteFrameSize
                    frameDuration: card.spriteFrameDuration
                    loops: Animation.Infinite
                    running: false
                    visible: card.spriteSource.length > 0 && card.hovered
                }
            }

            ColumnLayout {
                Layout.fillWidth: true
                Layout.leftMargin: root.compact ? 3 : 6
                Layout.rightMargin: root.compact ? 3 : 6
                Layout.topMargin: 1

                Text {
                    Layout.fillWidth: true
                    text: card.titleText
                    color: root.theme.welcomeText
                    font.family: root.theme.fontFamily
                    font.pixelSize: root.compact ? 13 : 14
                    font.weight: Font.DemiBold
                    horizontalAlignment: Text.AlignHCenter
                    elide: Text.ElideRight
                }
            }
        }

        background: Rectangle {
            radius: 5
            color: card.hovered || card.pressed ? root.theme.welcomeOptionBackground : "transparent"
            border.width: 1
            border.color: card.visualFocus ? root.theme.welcomeText
                        : card.hovered ? root.theme.mutedText
                        : root.theme.welcomeCardBorder

            Behavior on color { ColorAnimation { duration: 15 } }
            Behavior on border.color { ColorAnimation { duration: 15 } }
        }
    }

    Rectangle {
        id: welcomeWindow
        anchors.centerIn: parent
        width: root.windowWidth
        height: Math.min(Math.max(555, body.implicitHeight), parent.height - (root.compact ? 20 : 48))
        color: root.theme.welcomeCardBackground
        clip: true

        MouseArea {
            anchors.fill: parent
            // Intercept clicks on the card background so they do not dismiss the splash screen
        }

        ColumnLayout {
            id: body
            anchors.fill: parent
            spacing: 0

            Image {
                id: heroImage
                Layout.fillWidth: true
                Layout.preferredHeight: root.heroHeight
                Layout.minimumHeight: root.heroHeight
                Layout.maximumHeight: root.heroHeight
                source: "../textures/welcome.png"
                sourceSize.width: Math.round(root.windowWidth * root.devicePixelRatio)
                sourceSize.height: Math.round(Math.round(root.windowWidth * root.devicePixelRatio) * 1081 / 1921)
                fillMode: Image.PreserveAspectCrop
                horizontalAlignment: Image.AlignHCenter
                verticalAlignment: Image.AlignVCenter
                smooth: true
                mipmap: true

                onStatusChanged: {
                    if (status === Image.Error && source == "../textures/welcome.png") {
                        source = "../../textures/welcome.png"
                    }
                }
            }

            ColumnLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.leftMargin: root.horizontalPadding
                Layout.rightMargin: root.horizontalPadding
                Layout.bottomMargin: root.bottomPadding
                spacing: 0

                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.bottomMargin: 14
                    spacing: 7

                    Text {
                        Layout.fillWidth: true
                        text: qsTr("Start a Project")
                        color: root.theme.welcomeText
                        font.family: root.theme.fontFamily
                        font.pixelSize: root.compact ? 21 : 24
                        font.weight: Font.Medium
                        font.letterSpacing: -0.5
                        horizontalAlignment: Text.AlignHCenter
                    }

                    Text {
                        Layout.fillWidth: true
                        text: qsTr("Choose a starting point for your simulation.")
                        color: root.theme.welcomeSubtext
                        font.family: root.theme.fontFamily
                        font.pixelSize: 13
                        font.weight: Font.Normal
                        horizontalAlignment: Text.AlignHCenter
                    }
                }

                GridLayout {
                    id: choicesGrid
                    Layout.alignment: Qt.AlignHCenter
                    columns: 3
                    columnSpacing: root.choiceSpacing
                    rowSpacing: root.choiceSpacing

                    Repeater {
                        id: choiceRepeater
                        model: [
                            {
                                titleText: qsTr("CHT Example"),
                                previewSource: "../textures/preview.png",
                                spriteSource: "../textures/preview_sheet.png",
                                spriteFrameCount: 110,
                                spriteFrameDuration: 34,
                                templateId: "cht"
                            },
                            {
                                titleText: qsTr("CFD Example"),
                                previewSource: "../textures/preview2.png",
                                spriteSource: "../textures/preview2_sheet.png",
                                spriteFrameCount: 218,
                                spriteFrameDuration: 17,
                                previewFillWidth: true,
                                templateId: "cfd"
                            },
                            {
                                titleText: qsTr("Empty Graph"),
                                previewSource: "../textures/grid.png",
                                templateId: ""
                            }
                        ]

                        delegate: ChoiceCard {
                            required property var modelData

                            titleText: modelData.titleText
                            previewSource: modelData.previewSource
                            spriteSource: modelData.spriteSource || ""
                            spriteFrameCount: modelData.spriteFrameCount || 0
                            spriteFrameDuration: modelData.spriteFrameDuration || 33
                            previewFillWidth: modelData.previewFillWidth || false

                            onClicked: {
                                if (modelData.templateId.length > 0) {
                                    root.templateRequested(modelData.templateId)
                                } else {
                                    root.emptyGraphRequested()
                                }
                            }
                        }
                    }
                }

                Button {
                    id: openProjectButton
                    Layout.alignment: Qt.AlignHCenter
                    Layout.topMargin: 19
                    topPadding: 5
                    bottomPadding: 5
                    leftPadding: 12
                    rightPadding: 12
                    hoverEnabled: true
                    onClicked: root.openProjectRequested()

                    contentItem: RowLayout {
                        spacing: 9

                        Image {
                            Layout.preferredWidth: 17
                            Layout.preferredHeight: 17
                            Layout.alignment: Qt.AlignVCenter
                            source: "../textures/icons/File/open/32w/Artboard 1.png"
                            sourceSize.width: 34
                            sourceSize.height: 34
                            fillMode: Image.PreserveAspectFit
                            smooth: true
                            layer.enabled: true
                            layer.effect: MultiEffect {
                                colorization: 1.0
                                colorizationColor: openProjectButton.hovered || openProjectButton.pressed
                                                    ? root.theme.welcomeText : root.theme.secondaryText
                            }
                        }

                        Text {
                            Layout.alignment: Qt.AlignVCenter
                            text: qsTr("Open Project")
                            color: openProjectButton.hovered || openProjectButton.pressed
                                   ? root.theme.welcomeText : root.theme.secondaryText
                            font.family: root.theme.fontFamily
                            font.pixelSize: 12
                            font.weight: Font.Medium
                        }
                    }

                    background: Item {}
                }
            }
        }

        Text {
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.rightMargin: 24
            anchors.topMargin: 20
            z: 3
            text: "v2.0.0"
            color: root.theme.welcomeSubtext
            font.family: root.theme.fontFamily
            font.pixelSize: 12
            font.weight: Font.Normal
            opacity: 0.7
        }

        Rectangle {
            anchors.fill: parent
            color: "transparent"
            border.width: 1
            border.color: root.theme.welcomeCardBorder
            z: 4
        }
    }
}
